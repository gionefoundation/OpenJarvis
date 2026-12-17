import { create } from 'zustand';
import { synthesizeSpeech, fetchTtsHealth } from './api';
import { stripStreamingThinkTags, toSpeakableText } from './message-text';

export type TtsState = 'idle' | 'loading' | 'speaking';

/**
 * Voice output is a single shared resource: one utterance at a time, for the
 * whole app. Streaming replies feed incremental clauses through a parallel
 * prefetch pipeline so speech begins right as text prints on the UI.
 */
interface TtsStore {
  state: TtsState;
  /** id of the message or stream currently loading or speaking, if any. */
  speakingId: string | null;
  error: string | null;
  /** Message whose read-aloud attempt failed, if any. */
  errorId: string | null;
  /** null until the health probe has answered. */
  available: boolean | null;
  /** Last message spoken by autoplay, so a re-render never repeats it. */
  autoSpokenId: string | null;
  speak: (id: string, text: string) => Promise<void>;
  feedStream: (streamKey: string, rawText: string) => void;
  finishStream: (streamKey: string, messageId: string, finalRawText: string) => void;
  hasActiveStream: (streamKey: string) => boolean;
  stop: () => void;
  ensureHealth: () => Promise<void>;
  markAutoSpoken: (id: string) => void;
}

interface QueuedAudioItem {
  text: string;
  promise: Promise<Blob | null>;
}

let audio: HTMLAudioElement | null = null;
let objectUrl: string | null = null;
let controllers = new Set<AbortController>();
let token = 0;
let healthProbe: Promise<void> | null = null;

// Active streaming / chunked playback state
let activeStreamKey: string | null = null;
let failedStreamKey: string | null = null;
let currentDisplayId: string | null = null;
let consumedRawIndex = 0;
let chunksQueued = 0;
let streamEnded = true;
let audioQueue: QueuedAudioItem[] = [];
let queueWakeup: (() => void) | null = null;
let cancelCurrentPlayback: (() => void) | null = null;
let activeLoopToken = 0;
let firstPlaySettled: (() => void) | null = null;

/** Only a stream ending in the active conversation may trigger autoplay. */
export function shouldAutoplayFinishedReply(
  previousStreamingConversationId: string | null,
  activeId: string | null,
  streamIsActive: boolean,
  lastMessage: { id: string; role: string } | undefined,
  autoSpokenId: string | null,
): boolean {
  return previousStreamingConversationId !== null
    && previousStreamingConversationId === activeId
    && !streamIsActive
    && lastMessage !== undefined
    && lastMessage.role === 'assistant'
    && lastMessage.id !== autoSpokenId;
}

function notifyQueue(): void {
  if (queueWakeup) {
    const fn = queueWakeup;
    queueWakeup = null;
    fn();
  }
}

function settleFirstPlay(): void {
  if (firstPlaySettled) {
    const fn = firstPlaySettled;
    firstPlaySettled = null;
    fn();
  }
}

function waitForQueue(): Promise<void> {
  return new Promise((resolve) => {
    queueWakeup = resolve;
  });
}

function releaseActiveAudio(): void {
  if (audio) {
    // Detach first so clearing src never emits a bogus Playback failed error.
    audio.onended = null;
    audio.onerror = null;
    audio.pause();
    audio.src = '';
    audio = null;
  }
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
  if (cancelCurrentPlayback) {
    const cancel = cancelCurrentPlayback;
    cancelCurrentPlayback = null;
    cancel();
  }
}

function cancelBrowserSpeech(): void {
  if (typeof window !== 'undefined' && 'speechSynthesis' in window && window.speechSynthesis) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // Ignore browser speechSynthesis cancel errors.
    }
  }
}

function pickBrowserVoice(voices: SpeechSynthesisVoice[]): SpeechSynthesisVoice | null {
  if (!voices.length) return null;
  const maleRe = /\b(madhur|prabhat|hemant|ravi|david|mark|george|alex|daniel|james|male)\b/i;
  const preferredFemaleRe = /\b(swara|neerja|kalpana|heera|lekha|veena|aditi|raveena|kajal)\b/i;

  const preferredNamed = voices.find((v) => preferredFemaleRe.test(v.name));
  if (preferredNamed) return preferredNamed;

  const hindiFemale = voices.find(
    (v) => v.lang.toLowerCase().startsWith('hi') && !maleRe.test(v.name),
  );
  if (hindiFemale) return hindiFemale;

  const indianEnglishFemale = voices.find(
    (v) => v.lang.toLowerCase() === 'en-in' && !maleRe.test(v.name),
  );
  if (indianEnglishFemale) return indianEnglishFemale;

  const anyIndianNonMale = voices.find((v) => {
    const lang = v.lang.toLowerCase();
    return (lang.startsWith('hi') || lang === 'en-in') && !maleRe.test(v.name);
  });
  if (anyIndianNonMale) return anyIndianNonMale;

  const englishFemale = voices.find(
    (v) => v.lang.toLowerCase().startsWith('en') && /\b(zira|aria|jenny|samantha|female)\b/i.test(v.name) && !maleRe.test(v.name),
  );
  if (englishFemale) return englishFemale;

  return voices.find((v) => !maleRe.test(v.name)) ?? null;
}

function speakWithBrowserFallback(
  text: string,
  mine: number,
  set: (partial: Partial<TtsStore>) => void,
): Promise<boolean> {
  if (
    typeof window === 'undefined'
    || !('speechSynthesis' in window)
    || !window.speechSynthesis
    || typeof SpeechSynthesisUtterance === 'undefined'
  ) {
    return Promise.resolve(false);
  }

  return new Promise<boolean>((resolve) => {
    try {
      const synth = window.speechSynthesis;
      const utterance = new SpeechSynthesisUtterance(text);
      const voice = pickBrowserVoice(synth.getVoices?.() ?? []);
      if (voice) {
        utterance.voice = voice;
        utterance.lang = voice.lang;
      } else {
        utterance.lang = 'hi-IN';
      }

      cancelCurrentPlayback = () => {
        utterance.onend = null;
        utterance.onerror = null;
        cancelBrowserSpeech();
        resolve(true);
      };

      utterance.onend = () => {
        cancelCurrentPlayback = null;
        if (mine === token && audioQueue.length === 0 && streamEnded) {
          set({ state: 'idle', speakingId: null });
        }
        resolve(true);
      };
      utterance.onerror = () => {
        cancelCurrentPlayback = null;
        resolve(false);
      };

      if (mine !== token) {
        cancelCurrentPlayback = null;
        resolve(true);
        return;
      }

      set({ state: 'speaking', speakingId: currentDisplayId });
      settleFirstPlay();
      synth.speak(utterance);
    } catch {
      cancelCurrentPlayback = null;
      resolve(false);
    }
  });
}

function teardown(): void {
  releaseActiveAudio();
  cancelBrowserSpeech();
  for (const ac of controllers) {
    ac.abort();
  }
  controllers.clear();
  activeStreamKey = null;
  currentDisplayId = null;
  consumedRawIndex = 0;
  chunksQueued = 0;
  streamEnded = true;
  audioQueue = [];
  notifyQueue();
  settleFirstPlay();
}

/**
 * Find the next speakable boundary inside `slice`. Returns the slice index to
 * cut at (inclusive of boundary punctuation/space), or -1 if we should wait
 * for more tokens to arrive.
 */
function findNextCutIndex(slice: string, isFirstChunk: boolean): number {
  if (!slice) return -1;

  // Do not cut mid-fenced code block; wait until it closes.
  const firstFence = slice.indexOf('```');
  if (firstFence !== -1) {
    const secondFence = slice.indexOf('```', firstFence + 3);
    if (secondFence === -1) return -1;
  }

  // Primary: complete sentence or newline boundary.
  const minSentence = isFirstChunk ? 8 : 18;
  const sentenceRe = /[.!?।](?:\s+|\n|$)|\n{1,}/g;
  let m: RegExpExecArray | null;
  while ((m = sentenceRe.exec(slice)) !== null) {
    const end = m.index + m[0].length;
    if (end >= minSentence) {
      return end;
    }
  }

  // Secondary fast dictation trigger on first chunk or long sentences.
  const clauseThreshold = isFirstChunk ? 16 : 100;
  if (slice.length >= clauseThreshold) {
    const clauseRe = /[,;:—–]\s+/g;
    while ((m = clauseRe.exec(slice)) !== null) {
      const end = m.index + m[0].length;
      if (end >= (isFirstChunk ? 12 : 45)) {
        return end;
      }
    }
  }

  const maxChars = isFirstChunk ? 36 : 160;
  if (slice.length >= maxChars) {
    const lastSpace = slice.lastIndexOf(' ', maxChars);
    if (lastSpace >= (isFirstChunk ? 12 : 20)) {
      return lastSpace + 1;
    }
  }

  return -1;
}

function enqueueChunkText(
  speakable: string,
  mine: number,
  set: (partial: Partial<TtsStore>) => void,
): void {
  const ac = new AbortController();
  controllers.add(ac);

  const promise = synthesizeSpeech(speakable, { signal: ac.signal })
    .then((blob) => (mine === token ? blob : null))
    .catch((err) => {
      if (mine !== token) return null;
      if (err instanceof DOMException && err.name === 'AbortError') return null;
      throw err;
    })
    .finally(() => {
      controllers.delete(ac);
    });

  audioQueue.push({ text: speakable, promise });
  chunksQueued += 1;
  notifyQueue();

  if (activeLoopToken !== mine) {
    void runPlaybackLoop(mine, set);
  }
}

async function runPlaybackLoop(
  mine: number,
  set: (partial: Partial<TtsStore>) => void,
): Promise<void> {
  if (activeLoopToken === mine) return;
  activeLoopToken = mine;

  try {
    while (mine === token) {
      if (audioQueue.length === 0) {
        if (streamEnded) break;
        await waitForQueue();
        continue;
      }

      const item = audioQueue.shift()!;
      let blob: Blob | null = null;
      try {
        blob = await item.promise;
      } catch (err) {
        const spokeFallback = await speakWithBrowserFallback(item.text, mine, set);
        if (spokeFallback) continue;
        throw err;
      }
      if (mine !== token) break;
      if (!blob) continue;

      const url = URL.createObjectURL(blob);
      objectUrl = url;
      const el = new Audio(url);
      audio = el;

      const endedPromise = new Promise<void>((resolve, reject) => {
        cancelCurrentPlayback = resolve;
        el.onended = () => {
          if (mine !== token) {
            resolve();
            return;
          }
          cancelCurrentPlayback = null;
          releaseActiveAudio();
          if (audioQueue.length === 0 && streamEnded) {
            set({ state: 'idle', speakingId: null });
          }
          resolve();
        };
        el.onerror = () => {
          cancelCurrentPlayback = null;
          reject(new Error('Playback failed'));
        };
      });
      // Prevent unhandled rejection if el.play() rejects synchronously/first.
      endedPromise.catch(() => {});

      await el.play();
      if (mine !== token) {
        cancelCurrentPlayback = null;
        break;
      }
      set({ state: 'speaking', speakingId: currentDisplayId });
      settleFirstPlay();

      await endedPromise;
    }

    if (mine === token) {
      set({ state: 'idle', speakingId: null });
    }
  } catch (err) {
    if (mine !== token) return;
    if (err instanceof DOMException && err.name === 'AbortError') return;
    const errOwner = currentDisplayId;
    if (activeStreamKey) {
      failedStreamKey = activeStreamKey;
    }
    teardown();
    set({
      state: 'idle',
      speakingId: null,
      error: err instanceof Error ? err.message : 'Speech synthesis failed',
      errorId: errOwner,
    });
  } finally {
    if (activeLoopToken === mine) {
      activeLoopToken = 0;
    }
    if (mine === token) {
      settleFirstPlay();
      if (audioQueue.length > 0 || !streamEnded) {
        void runPlaybackLoop(mine, set);
      }
    }
  }
}

function drainIncrementalChunks(
  rawText: string,
  flushAll: boolean,
  mine: number,
  set: (partial: Partial<TtsStore>) => void,
): void {
  const cleanRaw = stripStreamingThinkTags(rawText);
  if (consumedRawIndex > cleanRaw.length) {
    consumedRawIndex = cleanRaw.length;
  }

  while (consumedRawIndex < cleanRaw.length && mine === token) {
    const remaining = cleanRaw.slice(consumedRawIndex);
    const cut = flushAll
      ? remaining.length
      : findNextCutIndex(remaining, chunksQueued === 0);

    if (cut <= 0) break;

    const rawSlice = remaining.slice(0, cut);
    consumedRawIndex += cut;

    const speakable = toSpeakableText(rawSlice);
    if (speakable) {
      enqueueChunkText(speakable, mine, set);
    }
  }
}

export const useTtsStore = create<TtsStore>((set, get) => ({
  state: 'idle',
  speakingId: null,
  error: null,
  errorId: null,
  available: null,
  autoSpokenId: null,

  ensureHealth: () => {
    if (healthProbe) return healthProbe;
    healthProbe = fetchTtsHealth()
      .then((health) => {
        set({ available: health.available });
        if (!health.available) healthProbe = null;
      })
      .catch(() => {
        set({ available: false });
        healthProbe = null;
      });
    return healthProbe;
  },

  markAutoSpoken: (id: string) => set({ autoSpokenId: id }),

  hasActiveStream: (streamKey: string) => activeStreamKey === streamKey,

  feedStream: (streamKey: string, rawText: string) => {
    if (!rawText || failedStreamKey === streamKey) return;
    if (activeStreamKey !== streamKey) {
      token += 1;
      teardown();
      failedStreamKey = null;
      activeStreamKey = streamKey;
      currentDisplayId = streamKey;
      streamEnded = false;
      set({ state: 'loading', speakingId: streamKey, error: null, errorId: null });
    }
    const mine = token;
    drainIncrementalChunks(rawText, false, mine, set);
  },

  finishStream: (streamKey: string, messageId: string, finalRawText: string) => {
    if (failedStreamKey === streamKey) {
      failedStreamKey = null;
      set({ autoSpokenId: messageId });
      return;
    }
    if (activeStreamKey !== streamKey) {
      const trimmed = toSpeakableText(finalRawText);
      if (!trimmed) return;
      set({ autoSpokenId: messageId });
      void get().speak(messageId, finalRawText);
      return;
    }

    const mine = token;
    currentDisplayId = messageId;
    set({ autoSpokenId: messageId, speakingId: messageId });
    drainIncrementalChunks(finalRawText, true, mine, set);
    streamEnded = true;
    activeStreamKey = null;
    notifyQueue();

    if (audioQueue.length === 0 && activeLoopToken !== mine && mine === token) {
      set({ state: 'idle', speakingId: null });
    }
  },

  speak: async (id: string, text: string) => {
    const trimmed = toSpeakableText(text);
    if (!trimmed) return;

    token += 1;
    const mine = token;
    teardown();
    currentDisplayId = id;
    streamEnded = false;
    set({ state: 'loading', speakingId: id, error: null, errorId: null });

    const started = new Promise<void>((resolve) => {
      firstPlaySettled = resolve;
    });

    // Split long replies by sentence/clause so chunk #1 starts immediately
    // while remaining sentences synthesize concurrently in the background.
    let offset = 0;
    const raw = stripStreamingThinkTags(text);
    while (offset < raw.length && mine === token) {
      const remaining = raw.slice(offset);
      const cut = findNextCutIndex(remaining, chunksQueued === 0);
      const step = cut > 0 ? cut : remaining.length;
      const slice = remaining.slice(0, step);
      offset += step;
      const speakable = toSpeakableText(slice);
      if (speakable) {
        enqueueChunkText(speakable, mine, set);
      }
    }
    streamEnded = true;
    notifyQueue();

    if (audioQueue.length === 0 && activeLoopToken !== mine && mine === token) {
      set({ state: 'idle', speakingId: null });
      settleFirstPlay();
      return;
    }

    await started;
  },

  stop: () => {
    token += 1;
    teardown();
    set({ state: 'idle', speakingId: null, error: null, errorId: null });
  },
}));

/** Test seam: reset module-level playback handles between cases. */
export function __resetTtsForTests(): void {
  teardown();
  token = 0;
  healthProbe = null;
  activeLoopToken = 0;
  failedStreamKey = null;
  useTtsStore.setState({
    state: 'idle',
    speakingId: null,
    error: null,
    errorId: null,
    available: null,
    autoSpokenId: null,
  });
}
