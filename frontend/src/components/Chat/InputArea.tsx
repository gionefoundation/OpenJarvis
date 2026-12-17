import { useState, useRef, useCallback, useEffect } from 'react';
import { Send, Square, Paperclip, Camera, Volume2, VolumeX, X as XIcon, FileText, Shield, ShieldCheck, Sparkles, Zap, ChevronDown, Check, Cpu } from 'lucide-react';
import { toast } from 'sonner';
import { useAppStore, generateId, type ExecutionMode } from '../../lib/store';
import { cancelChatRequest, streamChat, streamResearch } from '../../lib/sse';
import { authHeaders, fetchSavings, getBase, uploadConnectorFiles } from '../../lib/api';
import { PermissionCenterModal } from './PermissionCenterModal';
import {
  classifyAttachmentFile,
  extractClipboardPayload,
  formatMessageWithAttachments,
  insertTextAtSelection,
  truncateAttachmentText,
} from '../../lib/attachments';
import { listConnectors, getSyncStatus } from '../../lib/connectors-api';
import { serializeToolCallArguments } from '../../lib/tool-call';
import {
  audioFromCompletionChunk,
  engineFromCompletionChunk,
  resolveChatEngine,
} from '../../lib/chat-telemetry';
import { MicButton } from './MicButton';
import { useSpeech } from '../../hooks/useSpeech';
import { useTtsStore } from '../../lib/tts';
import type {
  ChatFileAttachment,
  ChatMessage,
  MessageTelemetry,
  ResearchSearchTrace,
  ResearchSource,
  TokenUsage,
  ToolCallInfo,
} from '../../types';

// While Deep Research is toggled on, poll connected sources for sync
// progress so we can surface "Searching over N items — sync in progress"
// next to the toggle. Polling is gated on `enabled` so toggling DR off
// stops the network chatter immediately.
function useResearchCorpusSync(enabled: boolean): {
  syncing: boolean;
  itemsSynced: number;
} {
  const [state, setState] = useState({ syncing: false, itemsSynced: 0 });

  useEffect(() => {
    if (!enabled) {
      setState({ syncing: false, itemsSynced: 0 });
      return;
    }
    let cancelled = false;

    const poll = async () => {
      try {
        const list = await listConnectors();
        const connected = list.filter((c) => c.connected);
        if (connected.length === 0) {
          if (!cancelled) setState({ syncing: false, itemsSynced: 0 });
          return;
        }
        const results = await Promise.all(
          connected.map(async (c) => {
            try {
              return await getSyncStatus(c.connector_id);
            } catch {
              return null;
            }
          }),
        );
        let syncing = false;
        let itemsSynced = 0;
        for (const r of results) {
          if (!r) continue;
          if (r.state === 'syncing') syncing = true;
          itemsSynced += r.items_synced ?? 0;
        }
        if (!cancelled) setState({ syncing, itemsSynced });
      } catch {
        // Network blip — leave previous state intact.
      }
    };

    poll();
    const interval = setInterval(poll, 5000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [enabled]);

  return state;
}

interface ImageAttachment {
  id: string;
  name: string;
  dataUrl: string;
}

interface PendingFileAttachment extends ChatFileAttachment {
  id: string;
}

const MAX_IMAGES = 4;
const MAX_FILES = 6;
const MAX_IMAGE_BYTES = 2 * 1024 * 1024;

const EXECUTION_MODES: Array<{
  value: ExecutionMode;
  label: string;
  description: string;
  icon: typeof Shield;
}> = [
  {
    value: 'review',
    label: 'Request Review',
    description: 'Run commands in sandbox; ask before sensitive operations.',
    icon: Shield,
  },
  {
    value: 'auto',
    label: 'Auto',
    description: 'Automatically decide if commands run.',
    icon: Sparkles,
  },
  {
    value: 'turbo',
    label: 'Turbo',
    description: 'Run all commands without restrictions.',
    icon: Zap,
  },
];

async function compressImageFile(file: File): Promise<ImageAttachment> {
  const rawUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error('Failed to read image'));
    reader.readAsDataURL(file);
  });
  // Resize safely via Canvas if large or > 1280px
  return await new Promise<ImageAttachment>((resolve) => {
    const img = new Image();
    img.onload = () => {
      const maxDim = 1280;
      let { width, height } = img;
      if (width > maxDim || height > maxDim || file.size > MAX_IMAGE_BYTES) {
        const scale = Math.min(1, maxDim / Math.max(width, height));
        width = Math.max(1, Math.round(width * scale));
        height = Math.max(1, Math.round(height * scale));
        const canvas = document.createElement('canvas');
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(img, 0, 0, width, height);
          resolve({
            id: generateId(),
            name: file.name || 'image.jpg',
            dataUrl: canvas.toDataURL('image/jpeg', 0.82),
          });
          return;
        }
      }
      resolve({ id: generateId(), name: file.name || 'image.png', dataUrl: rawUrl });
    };
    img.onerror = () => resolve({ id: generateId(), name: file.name || 'image', dataUrl: rawUrl });
    img.src = rawUrl;
  });
}

export function InputArea() {
  const [input, setInput] = useState('');
  const [attachments, setAttachments] = useState<ImageAttachment[]>([]);
  const [fileAttachments, setFileAttachments] = useState<PendingFileAttachment[]>([]);
  const [uploadingFiles, setUploadingFiles] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [execMenuOpen, setExecMenuOpen] = useState(false);
  const [permOpen, setPermOpen] = useState(false);
  const [mcpReady, setMcpReady] = useState<boolean | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const execMenuRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const activeReqIdRef = useRef<string>('');

  const activeId = useAppStore((s) => s.activeId);
  const selectedModel = useAppStore((s) => s.selectedModel);
  const streamState = useAppStore((s) => s.streamState);
  const messages = useAppStore((s) => s.messages);
  const speechEnabled = useAppStore((s) => s.settings.speechEnabled);
  const voiceOutputEnabled = useAppStore((s) => s.settings.voiceOutputEnabled);
  const voiceAutoplay = useAppStore((s) => s.settings.voiceAutoplay);
  const updateSettings = useAppStore((s) => s.updateSettings);
  const maxTokens = useAppStore((s) => s.settings.maxTokens);
  const temperature = useAppStore((s) => s.settings.temperature);
  const createConversation = useAppStore((s) => s.createConversation);
  const addMessage = useAppStore((s) => s.addMessage);
  const updateLastAssistant = useAppStore((s) => s.updateLastAssistant);
  const setStreamState = useAppStore((s) => s.setStreamState);
  const resetStream = useAppStore((s) => s.resetStream);
  const modelLoading = useAppStore((s) => s.modelLoading);
  const deepResearch = useAppStore((s) => s.deepResearch);
  const executionMode = useAppStore((s) => s.executionMode);
  const setExecutionMode = useAppStore((s) => s.setExecutionMode);
  const setCommandPaletteOpen = useAppStore((s) => s.setCommandPaletteOpen);
  const corpusSync = useResearchCorpusSync(deepResearch);
  const isCurrentChatStreaming = streamState.isStreaming && streamState.conversationId === activeId;

  useEffect(() => {
    let cancelled = false;
    const base = getBase();
    fetch(`${base}/v1/permissions/fs`, { headers: authHeaders() })
      .then((r) => {
        if (!cancelled) setMcpReady(r.ok);
      })
      .catch(() => {
        if (!cancelled) setMcpReady(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!execMenuOpen) return;
    const handlePointerDown = (e: MouseEvent) => {
      if (execMenuRef.current && !execMenuRef.current.contains(e.target as Node)) {
        setExecMenuOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setExecMenuOpen(false);
    };
    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [execMenuOpen]);

  const {
    state: speechState,
    error: speechError,
    available: speechAvailable,
    startRecording,
    stopRecording,
  } = useSpeech();

  // Abort in-flight stream when the user switches models mid-generation.
  // This prevents errors from trying to continue a stream with a stale model.
  const prevModelRef = useRef(selectedModel);
  useEffect(() => {
    if (prevModelRef.current !== selectedModel && streamState.isStreaming) {
      abortRef.current?.abort();
      abortRef.current = null;
      useTtsStore.getState().stop();
      resetStream();
    }
    prevModelRef.current = selectedModel;
  }, [selectedModel, streamState.isStreaming, resetStream]);

  const micDisabled = !speechAvailable || streamState.isStreaming;
  const micReason: 'not-enabled' | 'no-backend' | 'streaming' | undefined =
    !speechAvailable ? 'no-backend'
    : streamState.isStreaming ? 'streaming'
    : undefined;

  useEffect(() => {
    if (speechError) {
      toast.error(speechError, { duration: 8000 });
    }
  }, [speechError]);

  const handleMicClick = useCallback(async () => {
    if (speechState === 'recording') {
      try {
        const text = await stopRecording();
        if (text) {
          setInput((prev) => (prev ? prev + ' ' + text : text));
        }
      } catch {
        // Error is captured in useSpeech
      }
    } else {
      await startRecording();
    }
  }, [speechState, startRecording, stopRecording]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 200) + 'px';
  }, [input]);

  const addFiles = useCallback(async (files: FileList | File[]) => {
    const incoming = Array.from(files);
    if (incoming.length === 0) return;

    const imageQueue: File[] = [];
    const textQueue: File[] = [];
    const docQueue: File[] = [];
    const unsupportedNames: string[] = [];

    for (const file of incoming) {
      const kind = classifyAttachmentFile(file);
      if (kind === 'image') imageQueue.push(file);
      else if (kind === 'text') textQueue.push(file);
      else if (kind === 'document') docQueue.push(file);
      else unsupportedNames.push(file.name || 'unknown file');
    }

    if (unsupportedNames.length > 0) {
      toast.error(
        `Unsupported file type: ${unsupportedNames.join(', ')}. Supported: images, text/log/code files, PDF, DOCX.`,
      );
    }

    if (imageQueue.length > 0) {
      const slots = MAX_IMAGES - attachments.length;
      if (slots <= 0) {
        toast.error(`Maximum ${MAX_IMAGES} images per message`);
      } else {
        try {
          const processed = await Promise.all(
            imageQueue.slice(0, slots).map(compressImageFile),
          );
          setAttachments((prev) => [...prev, ...processed].slice(0, MAX_IMAGES));
        } catch (err: any) {
          toast.error(err?.message || 'Failed to read attached image');
        }
      }
    }

    if (textQueue.length > 0) {
      const slots = MAX_FILES - fileAttachments.length;
      if (slots <= 0) {
        toast.error(`Maximum ${MAX_FILES} files per message`);
      } else {
        const added: PendingFileAttachment[] = [];
        for (const file of textQueue.slice(0, slots)) {
          try {
            const raw = await file.text();
            const { content, truncated } = truncateAttachmentText(raw);
            if (truncated) {
              toast.warning(`${file.name} was truncated to fit context limits`);
            }
            added.push({
              id: generateId(),
              name: file.name,
              kind: 'text',
              size: file.size,
              content,
              truncated,
            });
          } catch (err: any) {
            toast.error(`Failed to read ${file.name}: ${err?.message || 'Unknown error'}`);
          }
        }
        if (added.length > 0) {
          setFileAttachments((prev) => [...prev, ...added].slice(0, MAX_FILES));
        }
      }
    }

    if (docQueue.length > 0) {
      const remainingSlots = Math.max(0, MAX_FILES - fileAttachments.length - textQueue.length);
      if (remainingSlots <= 0) {
        toast.error(`Maximum ${MAX_FILES} files per message`);
      } else {
        setUploadingFiles(true);
        try {
          for (const file of docQueue.slice(0, remainingSlots)) {
            try {
              const res = await uploadConnectorFiles([file]);
              setFileAttachments((prev) =>
                [
                  ...prev,
                  {
                    id: generateId(),
                    name: file.name,
                    kind: 'document' as const,
                    size: file.size,
                    chunksAdded: res.chunks_added,
                  },
                ].slice(0, MAX_FILES),
              );
              toast.success(
                `Uploaded ${file.name} (${res.chunks_added} chunk${res.chunks_added === 1 ? '' : 's'} indexed)`,
              );
            } catch (err: any) {
              toast.error(`Upload failed for ${file.name}: ${err?.message || 'Unknown error'}`);
            }
          }
        } finally {
          setUploadingFiles(false);
        }
      }
    }
  }, [attachments.length, fileAttachments.length]);

  const handleCaptureScreen = useCallback(async () => {
    try {
      const res = await fetch(`${getBase()}/v1/capture/screen`, { headers: authHeaders() });
      const data = await res.json();
      if (!data.ok || !data.data_url) {
        toast.error(data.error || 'Screen capture failed');
        return;
      }
      setAttachments((prev) =>
        [...prev, { id: generateId(), name: 'screen-capture.jpg', dataUrl: data.data_url }].slice(0, MAX_IMAGES),
      );
      toast.success('Screen captured and attached');
    } catch {
      toast.error('Unable to capture screen');
    }
  }, []);

  const handlePaste = useCallback(
    (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
      const { files, text } = extractClipboardPayload(e.clipboardData);
      if (files.length === 0) {
        return;
      }
      e.preventDefault();
      if (text) {
        const el = textareaRef.current;
        const start = el?.selectionStart;
        const end = el?.selectionEnd;
        setInput((prev) => insertTextAtSelection(prev, text, start, end));
      }
      void addFiles(files);
    },
    [addFiles],
  );

  const stopStreaming = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    if (activeReqIdRef.current) {
      void cancelChatRequest(activeReqIdRef.current);
      activeReqIdRef.current = '';
    }
    useTtsStore.getState().stop();
    resetStream();
  }, [resetStream]);

  const sendMessage = useCallback(async () => {
    const content = input.trim();
    const hasAttachments = attachments.length > 0 || fileAttachments.length > 0;
    if ((!content && !hasAttachments) || streamState.isStreaming || uploadingFiles) return;
    if (!selectedModel) {
      toast.error('Pick a model first (⌘K)');
      return;
    }

    const attachedImages = attachments.map((a) => a.dataUrl);
    const sentFiles: ChatFileAttachment[] = fileAttachments.map(({ id: _id, ...rest }) => rest);
    const effectiveText =
      content ||
      (attachedImages.length > 0 && sentFiles.length === 0
        ? 'Please describe and analyze the attached image(s).'
        : 'Please analyze the attached file(s).');
    setInput('');
    setAttachments([]);
    setFileAttachments([]);

    let convId = activeId;
    if (!convId) {
      convId = createConversation(selectedModel);
    }

    const userMsg: ChatMessage = {
      id: generateId(),
      role: 'user',
      content: effectiveText,
      images: attachedImages.length > 0 ? attachedImages : undefined,
      attachments: sentFiles.length > 0 ? sentFiles : undefined,
      timestamp: Date.now(),
    };
    addMessage(convId, userMsg);

    // Build API messages cleanly (bound history sent to recent messages to avoid bloat)
    const currentMessages = useAppStore.getState().messages;
    const boundedHistory = currentMessages.slice(-16);
    const apiMessages = boundedHistory.map((m) => {
      const formattedText =
        m.role === 'user'
          ? formatMessageWithAttachments(m.content, m.attachments)
          : m.content;
      if (m.role === 'user' && m.images && m.images.length > 0) {
        return {
          role: m.role,
          content: [
            { type: 'text', text: formattedText },
            ...m.images.map((url) => ({ type: 'image_url', image_url: { url } })),
          ],
        };
      }
      return { role: m.role, content: formattedText };
    });

    const assistantMsg: ChatMessage = {
      id: generateId(),
      role: 'assistant',
      content: '',
      timestamp: Date.now(),
      isResearch: deepResearch || undefined,
    };
    addMessage(convId, assistantMsg);

    // Start streaming
    const startTime = Date.now();
    const controller = new AbortController();
    abortRef.current = controller;
    const reqId = `req-${generateId()}`;
    activeReqIdRef.current = reqId;

    let accumulatedContent = '';
    let usage: TokenUsage | undefined;
    let complexity: { score: number; tier: string; suggested_max_tokens: number } | undefined;
    let audioMeta: { url: string } | undefined;
    let routedEngine: string | undefined;
    const toolCalls: ToolCallInfo[] = [];
    const researchTraces: ResearchSearchTrace[] = [];
    const researchSourcesByRef = new Map<number, ResearchSource>();
    const flushSources = () =>
      Array.from(researchSourcesByRef.values()).sort((a, b) => a.ref - b.ref);
    let lastFlush = 0;
    let ttftMs: number | undefined;

    setStreamState({
      conversationId: convId,
      isStreaming: true,
      phase: deepResearch ? 'Researching...' : 'Generating...',
      elapsedMs: 0,
      activeToolCalls: [],
      content: '',
    });
    useAppStore.getState().addLogEntry({
      timestamp: Date.now(),
      level: 'info',
      category: 'chat',
      message: deepResearch
        ? `Research: "${content.slice(0, 80)}${content.length > 80 ? '...' : ''}"`
        : `Request: "${content.slice(0, 80)}${content.length > 80 ? '...' : ''}" → ${selectedModel}`,
    });

    try {
      if (deepResearch) {
        const researchQuery = formatMessageWithAttachments(effectiveText, sentFiles);
        for await (const ev of streamResearch(
          researchQuery,
          selectedModel,
          controller.signal,
        )) {
          if (ev.type === 'search_call') {
            const trace: ResearchSearchTrace = {
              id: generateId(),
              query: ev.arguments?.query ?? '',
              person: ev.arguments?.person,
              timeRange: ev.arguments?.time_range,
              status: 'pending',
            };
            researchTraces.push(trace);
            setStreamState({ phase: `Searching: ${trace.query}` });
            updateLastAssistant(
              convId,
              accumulatedContent,
              undefined,
              undefined,
              undefined,
              undefined,
              [...researchTraces],
              flushSources(),
            );
            useAppStore.getState().addLogEntry({
              timestamp: Date.now(),
              level: 'info',
              category: 'tool',
              message: `Search: "${trace.query}"${trace.person ? ` (person: ${trace.person})` : ''}`,
            });
          } else if (ev.type === 'search_result') {
            const pending = [...researchTraces].reverse().find((t) => t.status === 'pending');
            if (pending) {
              pending.status = 'complete';
              pending.numHits = ev.num_hits;
              pending.topTitles = ev.top_titles;
            }
            if (ev.sources) {
              for (const src of ev.sources) {
                if (src && typeof src.ref === 'number' && !researchSourcesByRef.has(src.ref)) {
                  researchSourcesByRef.set(src.ref, src);
                }
              }
            }
            updateLastAssistant(
              convId,
              accumulatedContent,
              undefined,
              undefined,
              undefined,
              undefined,
              [...researchTraces],
              flushSources(),
            );
          } else if (ev.type === 'synthesis') {
            if (!ttftMs) ttftMs = Date.now() - startTime;
            accumulatedContent += ev.text;
            setStreamState({ content: accumulatedContent, phase: '' });
            const now = Date.now();
            if (now - lastFlush >= 80) {
              updateLastAssistant(
                convId,
                accumulatedContent,
                undefined,
                undefined,
                undefined,
                undefined,
                [...researchTraces],
                flushSources(),
              );
              lastFlush = now;
            }
          } else if (ev.type === 'system_metrics') {
            // Live GPU sample — feed straight to the System panel so Power
            // (W) and Energy (kJ) tick up in real time as the agent runs.
            useAppStore.getState().setLiveEnergy({
              power_w: ev.power_w,
              energy_j: ev.energy_j,
              duration_s: ev.duration_s,
            });
          } else if (ev.type === 'error') {
            // Backend setup/worker failure (Ollama down, planner model
            // missing, KnowledgeStore locked, etc.). Without surfacing the
            // message, the user sees only the generic "No response was
            // generated" fallback and has no way to self-diagnose.
            const msg = ev.message || 'Research failed (no detail provided)';
            accumulatedContent = accumulatedContent
              ? `${accumulatedContent}\n\n**Research stopped:** ${msg}`
              : `**Research failed:** ${msg}`;
            setStreamState({ content: accumulatedContent, phase: '' });
            useAppStore.getState().addLogEntry({
              timestamp: Date.now(),
              level: 'error',
              category: 'chat',
              message: `Deep Research error: ${msg}`,
            });
            toast.error(msg, { duration: 8000 });
          } else if (ev.type === 'done') {
            if (ev.usage) {
              usage = {
                prompt_tokens: ev.usage.prompt_tokens ?? 0,
                completion_tokens: ev.usage.completion_tokens ?? 0,
                total_tokens:
                  ev.usage.total_tokens ??
                  (ev.usage.prompt_tokens ?? 0) +
                    (ev.usage.completion_tokens ?? 0),
              };
              // Optimistically roll this research turn into the session
              // counters so the Session panel updates the moment the
              // stream finishes, regardless of how /v1/savings aggregates
              // research telemetry server-side.
              useAppStore.getState().incrementSavings(usage);
            }
            // Hold the final live numbers visible for a beat so the panel
            // doesn't flash to 0 between the SSE close and the next
            // /v1/telemetry/energy poll picking up the persisted record.
            window.setTimeout(() => {
              useAppStore.getState().setLiveEnergy(null);
            }, 1500);
            break;
          }
        }
      } else {
      for await (const sseEvent of streamChat(
        { model: selectedModel, messages: apiMessages, stream: true, temperature, max_tokens: maxTokens, request_id: activeReqIdRef.current },
        controller.signal,
      )) {
        const eventName = sseEvent.event;

        if (eventName === 'agent_turn_start') {
          setStreamState({ phase: 'Agent thinking...' });
        } else if (eventName === 'inference_start') {
          setStreamState({ phase: 'Generating...' });
          useAppStore.getState().addLogEntry({
            timestamp: Date.now(), level: 'info', category: 'chat',
            message: `Generating with ${selectedModel}...`,
          });
        } else if (eventName === 'tool_call_start') {
          try {
            const data = JSON.parse(sseEvent.data);
            const tc: ToolCallInfo = {
              id: generateId(),
              tool: data.tool,
              arguments: serializeToolCallArguments(data.arguments),
              status: 'running',
            };
            toolCalls.push(tc);
            setStreamState({
              phase: `Calling ${data.tool}...`,
              activeToolCalls: [...toolCalls],
            });
            updateLastAssistant(convId, accumulatedContent, [...toolCalls]);
            useAppStore.getState().addLogEntry({
              timestamp: Date.now(), level: 'info', category: 'tool',
              message: `Calling ${data.tool}(${serializeToolCallArguments(data.arguments)})`,
            });
          } catch {}
        } else if (eventName === 'tool_call_end') {
          try {
            const data = JSON.parse(sseEvent.data);
            const tc = toolCalls.find(
              (t) => t.tool === data.tool && t.status === 'running',
            );
            if (tc) {
              tc.status = data.success ? 'success' : 'error';
              tc.latency = data.latency;
              tc.result = data.result;
            }
            setStreamState({
              phase: 'Generating...',
              activeToolCalls: [...toolCalls],
            });
            updateLastAssistant(convId, accumulatedContent, [...toolCalls]);
          } catch {}
        } else {
          try {
            const data = JSON.parse(sseEvent.data);
            const delta = data.choices?.[0]?.delta;
            if (data.usage) usage = data.usage;
            if (data.complexity) complexity = data.complexity;
            audioMeta = audioFromCompletionChunk(data) ?? audioMeta;
            routedEngine = engineFromCompletionChunk(data) ?? routedEngine;
            if (delta?.content) {
              if (!ttftMs) ttftMs = Date.now() - startTime;
              accumulatedContent += delta.content;
              setStreamState({ content: accumulatedContent, phase: '' });

              const now = Date.now();
              if (now - lastFlush >= 80) {
                updateLastAssistant(
                  convId,
                  accumulatedContent,
                  toolCalls.length > 0 ? [...toolCalls] : undefined,
                );
                lastFlush = now;
              }
            }
            if (data.choices?.[0]?.finish_reason === 'stop') break;
          } catch {}
        }
      }
      }
    } catch (err: any) {
      if (err.name === 'AbortError') {
        // User cancelled or model switch — keep whatever was accumulated
        if (!accumulatedContent) accumulatedContent = '(Generation stopped)';
      } else {
        const errMsg = err?.message || String(err);
        accumulatedContent =
          accumulatedContent || `Error: ${errMsg}`;
        useAppStore.getState().addLogEntry({
          timestamp: Date.now(), level: 'error', category: 'chat',
          message: `Stream error: ${errMsg}`,
        });
      }
      // If we tore out mid-research, make sure the live System panel
      // numbers don't get stuck on the last sample.
      useAppStore.getState().setLiveEnergy(null);
    } finally {
      if (!accumulatedContent) {
        accumulatedContent = 'No response was generated. Please try again.';
      }
      const totalMs = Date.now() - startTime;
      const appState = useAppStore.getState();
      const selectedOwner = appState.models.find((m) => m.id === selectedModel)?.owned_by;
      const engineLabel = resolveChatEngine({
        routedEngine,
        serverEngine: appState.serverInfo?.engine,
        selectedModel,
        selectedOwner,
      });
      const telemetry: MessageTelemetry = {
        engine: engineLabel,
        model_id: selectedModel,
        total_ms: totalMs,
        ttft_ms: ttftMs,
        tokens_per_sec: usage?.completion_tokens
          ? usage.completion_tokens / (totalMs / 1000)
          : undefined,
        complexity_score: complexity?.score,
        complexity_tier: complexity?.tier,
        suggested_max_tokens: complexity?.suggested_max_tokens,
      };
      // audioMeta comes from the completion itself, above: the server sets it
      // only when this run produced audio.
      if (abortRef.current !== controller) {
        return;
      }

      updateLastAssistant(
        convId,
        accumulatedContent,
        toolCalls.length > 0 ? toolCalls : undefined,
        usage,
        telemetry,
        audioMeta,
        researchTraces.length > 0 ? researchTraces : undefined,
        researchSourcesByRef.size > 0 ? flushSources() : undefined,
      );
      resetStream();
      useAppStore.getState().addLogEntry({
        timestamp: Date.now(), level: 'info', category: 'chat',
        message: `Response: ${accumulatedContent.length} chars`,
      });
      abortRef.current = null;

      // Research path updates session counters optimistically from the
      // `done` event's usage payload — re-fetching here would overwrite
      // it with a potentially stale snapshot if the server's research
      // telemetry hasn't been merged into /v1/savings yet.
      if (!deepResearch) {
        fetchSavings()
          .then((data) => useAppStore.getState().setSavings(data))
          .catch(() => {});
      }
    }
  }, [
    input,
    attachments,
    fileAttachments,
    uploadingFiles,
    activeId,
    selectedModel,
    streamState.isStreaming,
    createConversation,
    addMessage,
    updateLastAssistant,
    setStreamState,
    resetStream,
    deepResearch,
    temperature,
    maxTokens,
  ]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <div
      className="px-4 pb-4 pt-2"
      style={{ maxWidth: 'var(--chat-max-width)', margin: '0 auto', width: '100%' }}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) {
          setDragging(false);
        }
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (e.dataTransfer?.files?.length) {
          void addFiles(e.dataTransfer.files);
        }
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*,.txt,.log,.md,.csv,.tsv,.json,.jsonl,.yaml,.yml,.xml,.html,.css,.js,.jsx,.ts,.tsx,.py,.pdf,.docx,.sql,.sh,.ps1,.bat,.ini,.conf,.toml"
        multiple
        hidden
        onChange={(e) => {
          if (e.target.files?.length) {
            void addFiles(e.target.files);
            e.target.value = '';
          }
        }}
      />
      {(attachments.length > 0 || fileAttachments.length > 0 || uploadingFiles) && (
        <div className="mb-2 flex flex-wrap gap-2 items-center">
          {attachments.map((att) => (
            <div
              key={att.id}
              className="relative group rounded-lg overflow-hidden border"
              style={{ borderColor: 'var(--color-border)', background: 'var(--color-surface)' }}
            >
              <img src={att.dataUrl} alt={att.name} className="h-14 w-14 object-cover" />
              <button
                type="button"
                onClick={() => setAttachments((prev) => prev.filter((x) => x.id !== att.id))}
                className="absolute top-0.5 right-0.5 p-0.5 rounded-full cursor-pointer"
                style={{ background: 'rgba(0,0,0,0.65)', color: 'white' }}
                title="Remove image"
              >
                <XIcon size={10} />
              </button>
            </div>
          ))}
          {fileAttachments.map((att) => (
            <div
              key={att.id}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs"
              style={{
                borderColor: 'var(--color-border)',
                background: 'var(--color-surface)',
                color: 'var(--color-text-secondary)',
              }}
            >
              <FileText size={13} style={{ color: 'var(--color-accent)', flexShrink: 0 }} />
              <span className="max-w-[180px] truncate font-medium">{att.name}</span>
              {att.kind === 'document' && typeof att.chunksAdded === 'number' && (
                <span className="text-[10px]" style={{ color: 'var(--color-text-tertiary)' }}>
                  ({att.chunksAdded} chunks)
                </span>
              )}
              <button
                type="button"
                onClick={() => setFileAttachments((prev) => prev.filter((x) => x.id !== att.id))}
                className="p-0.5 rounded-full cursor-pointer hover:opacity-80"
                style={{ color: 'var(--color-text-tertiary)' }}
                title="Remove file"
              >
                <XIcon size={12} />
              </button>
            </div>
          ))}
          {uploadingFiles && (
            <span className="text-xs" style={{ color: 'var(--color-text-tertiary)' }}>
              Uploading file...
            </span>
          )}
        </div>
      )}
      {deepResearch && corpusSync.syncing && corpusSync.itemsSynced > 0 && (
        <div
          className="mb-2 text-[11px] leading-snug"
          style={{ color: 'var(--color-text-tertiary)' }}
        >
          Searching over{' '}
          <span key={corpusSync.itemsSynced} className="sync-bump" style={{ color: 'var(--color-text-secondary)' }}>
            {corpusSync.itemsSynced.toLocaleString()}
          </span>{' '}
          items — sync in progress, results will improve as more data is indexed.
        </div>
      )}
      <div
        className="flex flex-col gap-2 rounded-2xl px-4 py-3 transition-shadow"
        style={{
          background: 'var(--color-input-bg)',
          border: `1px solid ${dragging ? 'var(--color-accent)' : 'var(--color-input-border)'}`,
          boxShadow: 'var(--shadow-sm)',
        }}
      >
        <textarea
          ref={textareaRef}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          onPaste={handlePaste}
          placeholder={selectedModel ? 'Ask anything, or run a command...' : 'Pick a model first (⌘K)...'}
          rows={1}
          className="w-full bg-transparent outline-none resize-none text-sm leading-relaxed"
          style={{ color: 'var(--color-text)', maxHeight: '200px' }}
          disabled={streamState.isStreaming || modelLoading}
        />
        <div className="flex items-center justify-between gap-2 flex-wrap pt-1 border-t" style={{ borderColor: 'var(--color-border)' }}>
          <div className="flex items-center gap-1.5 flex-wrap">
            <button
              type="button"
              onClick={() => setCommandPaletteOpen(true)}
              disabled={streamState.isStreaming}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium transition-colors cursor-pointer disabled:cursor-default disabled:opacity-50"
              style={{
                background: 'var(--color-surface)',
                border: '1px solid var(--color-border)',
                color: 'var(--color-text-secondary)',
              }}
              title="Switch model (⌘K)"
            >
              <Cpu size={12} style={{ color: 'var(--color-accent)' }} />
              <span className="max-w-[160px] truncate">
                {!selectedModel || selectedModel === 'auto' || selectedModel === 'coding combo'
                  ? 'Auto (Prompt-Routed)'
                  : selectedModel}
              </span>
              <ChevronDown size={11} className="opacity-70" />
            </button>
            {(() => {
              const activeMode = EXECUTION_MODES.find((m) => m.value === executionMode) ?? EXECUTION_MODES[1];
              const ActiveIcon = activeMode.icon;
              const isTurbo = activeMode.value === 'turbo';
              const isReview = activeMode.value === 'review';
              return (
                <div ref={execMenuRef} className="relative">
                  <button
                    type="button"
                    onClick={() => setExecMenuOpen((o) => !o)}
                    disabled={streamState.isStreaming}
                    aria-haspopup="listbox"
                    aria-expanded={execMenuOpen}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium transition-colors cursor-pointer disabled:cursor-default disabled:opacity-50"
                    style={{
                      background: isTurbo
                        ? 'rgba(245, 158, 11, 0.12)'
                        : isReview
                          ? 'var(--color-accent-subtle)'
                          : 'transparent',
                      border: `1px solid ${
                        isTurbo
                          ? 'rgba(245, 158, 11, 0.55)'
                          : isReview
                            ? 'var(--color-accent)'
                            : 'var(--color-border)'
                      }`,
                      color: isTurbo
                        ? '#f59e0b'
                        : isReview
                          ? 'var(--color-accent)'
                          : 'var(--color-text-secondary)',
                    }}
                    title={`Execution Mode: ${activeMode.label} — ${activeMode.description}`}
                  >
                    <ActiveIcon size={12} />
                    <span>{activeMode.label}</span>
                    <ChevronDown size={11} className="opacity-70" />
                  </button>
                  {execMenuOpen && (
                    <div
                      role="listbox"
                      aria-label="Execution Mode"
                      className="absolute bottom-full left-0 mb-1.5 z-50 w-72 rounded-xl p-1.5 shadow-lg"
                      style={{
                        background: 'var(--color-surface)',
                        border: '1px solid var(--color-border)',
                      }}
                    >
                      <div
                        className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider"
                        style={{ color: 'var(--color-text-tertiary)' }}
                      >
                        Execution Mode
                      </div>
                      {EXECUTION_MODES.map((opt) => {
                        const Icon = opt.icon;
                        const selected = opt.value === executionMode;
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            role="option"
                            aria-selected={selected}
                            onClick={() => {
                              setExecutionMode(opt.value);
                              setExecMenuOpen(false);
                            }}
                            className="w-full flex items-start gap-2.5 px-2.5 py-2 rounded-lg text-left transition-colors cursor-pointer"
                            style={{
                              background: selected ? 'var(--color-accent-subtle)' : 'transparent',
                              color: 'var(--color-text)',
                            }}
                          >
                            <Icon
                              size={14}
                              className="mt-0.5 shrink-0"
                              style={{
                                color:
                                  opt.value === 'turbo'
                                    ? '#f59e0b'
                                    : selected
                                      ? 'var(--color-accent)'
                                      : 'var(--color-text-tertiary)',
                              }}
                            />
                            <div className="flex-1 min-w-0">
                              <div className="flex items-center justify-between gap-2 text-xs font-medium">
                                <span>{opt.label}</span>
                                {selected && <Check size={12} style={{ color: 'var(--color-accent)' }} />}
                              </div>
                              <div
                                className="text-[11px] leading-snug mt-0.5"
                                style={{ color: 'var(--color-text-tertiary)' }}
                              >
                                {opt.description}
                              </div>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })()}
            <button
              type="button"
              onClick={() => setPermOpen(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs transition-colors cursor-pointer"
              style={{
                background: 'transparent',
                border: '1px solid var(--color-border)',
                color: 'var(--color-text-secondary)',
              }}
              title="Open Permissions & MCP Computer-Use Centre"
            >
              <ShieldCheck size={12} />
              <span>MCP &amp; Permissions</span>
              <span
                className="inline-block w-1.5 h-1.5 rounded-full"
                style={{
                  background: mcpReady === true ? '#22c55e' : mcpReady === false ? '#f59e0b' : 'var(--color-text-tertiary)',
                }}
              />
            </button>
            <button
              type="button"
              onClick={() => {
                const next = !(voiceOutputEnabled && voiceAutoplay);
                updateSettings({ voiceOutputEnabled: next, voiceAutoplay: next });
              }}
              className="inline-flex items-center gap-1.5 px-2 py-1 rounded-full text-xs transition-colors cursor-pointer"
              style={{
                background: voiceOutputEnabled && voiceAutoplay ? 'var(--color-accent-subtle)' : 'transparent',
                border: `1px solid ${voiceOutputEnabled && voiceAutoplay ? 'var(--color-accent)' : 'var(--color-border)'}`,
                color: voiceOutputEnabled && voiceAutoplay ? 'var(--color-accent)' : 'var(--color-text-tertiary)',
              }}
              title="Toggle streaming voice output"
            >
              {voiceOutputEnabled && voiceAutoplay ? <Volume2 size={12} /> : <VolumeX size={12} />}
              <span className="hidden sm:inline">Voice</span>
            </button>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => void handleCaptureScreen()}
              disabled={streamState.isStreaming}
              className="p-1.5 rounded-lg transition-colors shrink-0 cursor-pointer disabled:opacity-40"
              style={{ color: 'var(--color-text-tertiary)' }}
              title="Capture screen as image attachment"
            >
              <Camera size={16} />
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={streamState.isStreaming || uploadingFiles}
              className="p-1.5 rounded-lg transition-colors shrink-0 cursor-pointer disabled:opacity-40"
              style={{ color: 'var(--color-text-tertiary)' }}
              title="Attach files or images (or drag/drop / Ctrl+V paste)"
            >
              <Paperclip size={16} />
            </button>
            {isCurrentChatStreaming ? (
              <button
                onClick={stopStreaming}
                className="p-2 rounded-xl transition-colors shrink-0 cursor-pointer"
                style={{ background: 'var(--color-error)', color: 'var(--color-on-accent)' }}
                title="Stop generating"
              >
                <Square size={16} />
              </button>
            ) : (
              <>
                <MicButton
                  state={speechState}
                  onClick={handleMicClick}
                  disabled={micDisabled}
                  reason={micReason}
                />
                <button
                  onClick={sendMessage}
                  disabled={streamState.isStreaming || uploadingFiles || (!input.trim() && attachments.length === 0 && fileAttachments.length === 0) || modelLoading || !selectedModel}
                  title={selectedModel ? 'Send message' : 'Pick a model first (⌘K)'}
                  className="p-2 rounded-xl transition-colors shrink-0 cursor-pointer disabled:opacity-30 disabled:cursor-default"
                  style={{
                    background: input.trim() || attachments.length > 0 || fileAttachments.length > 0 ? 'var(--color-accent)' : 'var(--color-bg-tertiary)',
                    color: input.trim() || attachments.length > 0 || fileAttachments.length > 0 ? 'white' : 'var(--color-text-tertiary)',
                  }}
                >
                  <Send size={16} />
                </button>
              </>
            )}
          </div>
        </div>
      </div>
      <PermissionCenterModal open={permOpen} initialTab="filesystem" onClose={() => setPermOpen(false)} />
      <div className="flex items-center justify-center mt-2 text-[11px]" style={{ color: 'var(--color-text-tertiary)' }}>
        <span>
          <kbd className="font-mono">Enter</kbd> to send &middot;{' '}
          <kbd className="font-mono">Shift+Enter</kbd> for new line &middot; Drop/paste files &amp; images
        </span>
      </div>
    </div>
  );
}
