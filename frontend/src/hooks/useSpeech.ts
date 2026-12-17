import { useState, useCallback, useRef, useEffect } from 'react';
import { transcribeAudio, fetchSpeechHealth, speechRecordingFilename } from '../lib/api';

export type SpeechState = 'idle' | 'recording' | 'transcribing';

export function speechHealthRetryDelay(attempt: number): number {
  const delays = [1_000, 2_000, 4_000, 8_000, 15_000];
  return delays[Math.min(Math.max(0, attempt), delays.length - 1)];
}

/**
 * Downsample Float32 PCM chunks to 16 kHz mono and encode as a standard
 * 16-bit RIFF WAV Blob so Whisper/PyAV never hits WebView2 WebM container bugs.
 */
export function encodeWav16k(chunks: Float32Array[], sourceSampleRate: number): Blob {
  let totalLen = 0;
  for (const c of chunks) totalLen += c.length;
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }

  const targetRate = 16_000;
  const ratio = sourceSampleRate > 0 ? sourceSampleRate / targetRate : 1;
  const outLength = Math.max(1, Math.floor(merged.length / ratio));
  const buffer = new ArrayBuffer(44 + outLength * 2);
  const view = new DataView(buffer);

  const writeStr = (pos: number, s: string) => {
    for (let i = 0; i < s.length; i += 1) {
      view.setUint8(pos + i, s.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + outLength * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, outLength * 2, true);

  for (let i = 0; i < outLength; i += 1) {
    const srcIdx = Math.min(merged.length - 1, Math.floor(i * ratio));
    const sample = Math.max(-1, Math.min(1, merged[srcIdx] ?? 0));
    view.setInt16(44 + i * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

interface PcmCapture {
  ctx: AudioContext;
  source: MediaStreamAudioSourceNode;
  processor: ScriptProcessorNode;
  samples: Float32Array[];
}

export function useSpeech() {
  const [state, setState] = useState<SpeechState>('idle');
  const [error, setError] = useState<string | null>(null);
  const [available, setAvailable] = useState(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const streamRef = useRef<MediaStream | null>(null);
  const pcmRef = useRef<PcmCapture | null>(null);

  // STT loads after the HTTP server starts. Retry health while it initializes
  // and after transient failures so an early negative probe cannot disable the
  // microphone until the next app restart.
  useEffect(() => {
    let disposed = false;
    let inFlight = false;
    let attempt = 0;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    const checkHealth = async () => {
      if (disposed || inFlight) return;
      inFlight = true;
      let isAvailable = false;
      try {
        const health = await fetchSpeechHealth();
        isAvailable = health.available;
      } catch {
        isAvailable = false;
      } finally {
        inFlight = false;
      }

      if (disposed) return;
      setAvailable(isAvailable);
      if (isAvailable) {
        if (retryTimer) clearTimeout(retryTimer);
        retryTimer = null;
        return;
      }

      retryTimer = setTimeout(() => {
        retryTimer = null;
        attempt += 1;
        void checkHealth();
      }, speechHealthRetryDelay(attempt));
    };

    const checkWhenVisible = () => {
      if (document.visibilityState !== 'hidden') {
        if (retryTimer) clearTimeout(retryTimer);
        retryTimer = null;
        void checkHealth();
      }
    };

    void checkHealth();
    window.addEventListener('focus', checkWhenVisible);
    document.addEventListener('visibilitychange', checkWhenVisible);

    return () => {
      disposed = true;
      if (retryTimer) clearTimeout(retryTimer);
      window.removeEventListener('focus', checkWhenVisible);
      document.removeEventListener('visibilitychange', checkWhenVisible);
      try {
        if (pcmRef.current) {
          pcmRef.current.processor.disconnect();
          pcmRef.current.source.disconnect();
          void pcmRef.current.ctx.close();
          pcmRef.current = null;
        }
      } catch {}
      try {
        if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
          mediaRecorderRef.current.stop();
        }
      } catch {}
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      mediaRecorderRef.current = null;
    };
  }, []);

  const startRecording = useCallback(async (): Promise<void> => {
    setError(null);

    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Microphone not supported in this browser');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const AudioCtx = window.AudioContext
        ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (AudioCtx) {
        const ctx = new AudioCtx();
        if (ctx.state === 'suspended') {
          await ctx.resume();
        }
        const source = ctx.createMediaStreamSource(stream);
        const processor = ctx.createScriptProcessor(4096, 1, 1);
        const samples: Float32Array[] = [];
        processor.onaudioprocess = (event) => {
          const input = event.inputBuffer.getChannelData(0);
          samples.push(new Float32Array(input));
        };
        source.connect(processor);
        processor.connect(ctx.destination);
        pcmRef.current = { ctx, source, processor, samples };
        mediaRecorderRef.current = null;
        setState('recording');
        return;
      }

      const preferredTypes = [
        'audio/webm;codecs=opus',
        'audio/webm',
        'audio/ogg;codecs=opus',
        'audio/mp4',
      ];
      const mimeType = typeof MediaRecorder.isTypeSupported === 'function'
        ? preferredTypes.find((t) => MediaRecorder.isTypeSupported(t))
        : undefined;
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      chunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };

      // Periodic chunks plus an explicit final flush make the final WebM
      // container much less likely to be empty/truncated in the desktop WebView.
      recorder.start(250);
      mediaRecorderRef.current = recorder;
      setState('recording');
    } catch {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      setError('Microphone access denied');
      setState('idle');
    }
  }, []);

  const stopRecording = useCallback(async (): Promise<string> => {
    const pcm = pcmRef.current;
    if (pcm) {
      pcmRef.current = null;
      setState('transcribing');
      try {
        pcm.processor.disconnect();
        pcm.source.disconnect();
      } catch {}
      const sampleRate = pcm.ctx.sampleRate || 16_000;
      try {
        await pcm.ctx.close();
      } catch {}
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;

      if (pcm.samples.length === 0) {
        const msg = 'No microphone audio was captured. Please record again and speak for a moment.';
        setState('idle');
        setError(msg);
        throw new Error(msg);
      }

      const blob = encodeWav16k(pcm.samples, sampleRate);
      try {
        const result = await transcribeAudio(blob, 'recording.wav');
        const text = (result.text ?? '').trim();
        setState('idle');
        if (!text) {
          const msg = 'No speech detected. Please speak clearly and try again.';
          setError(msg);
          throw new Error(msg);
        }
        return text;
      } catch (err) {
        setState('idle');
        const msg = err instanceof Error ? err.message : 'Transcription failed';
        setError(msg);
        throw err;
      }
    }

    return new Promise((resolve, reject) => {
      const recorder = mediaRecorderRef.current;
      if (!recorder || recorder.state !== 'recording') {
        reject(new Error('Not recording'));
        return;
      }

      recorder.onstop = async () => {
        setState('transcribing');

        // Stop all audio tracks
        streamRef.current?.getTracks().forEach((track) => track.stop());
        streamRef.current = null;

        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' });
        chunksRef.current = [];

        try {
          const filename = speechRecordingFilename(blob.type);
          const result = await transcribeAudio(blob, filename);
          const text = (result.text ?? '').trim();
          setState('idle');
          if (!text) {
            const msg = 'No speech detected. Please speak clearly and try again.';
            setError(msg);
            reject(new Error(msg));
            return;
          }
          resolve(text);
        } catch (err) {
          setState('idle');
          const msg = err instanceof Error ? err.message : 'Transcription failed';
          setError(msg);
          reject(err);
        }
      };

      try {
        recorder.requestData();
      } catch {
        // Some WebView implementations flush the final chunk as part of stop().
      }
      try {
        recorder.stop();
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Could not stop microphone recording';
        setState('idle');
        streamRef.current?.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
        reject(new Error(msg));
      }
    });
  }, []);

  return {
    state,
    error,
    available,
    startRecording,
    stopRecording,
    isRecording: state === 'recording',
    isTranscribing: state === 'transcribing',
  };
}
