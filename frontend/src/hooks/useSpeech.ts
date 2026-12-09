import { useState, useCallback, useRef, useEffect } from 'react';
import { transcribeAudio, fetchSpeechHealth, speechRecordingFilename } from '../lib/api';

export type SpeechState = 'idle' | 'recording' | 'transcribing';

export function speechHealthRetryDelay(attempt: number): number {
  const delays = [1_000, 2_000, 4_000, 8_000, 15_000];
  return delays[Math.min(Math.max(0, attempt), delays.length - 1)];
}

export function useSpeech() {
  const [state, setState] = useState<SpeechState>('idle');
  const [error, setError] = useState<string | null>(null);
  const [available, setAvailable] = useState(false);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const streamRef = useRef<MediaStream | null>(null);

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

      const recorder = new MediaRecorder(stream);
      chunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };

      // Periodic chunks plus an explicit final flush make the final WebM
      // container much less likely to be empty/truncated in the desktop WebView.
      recorder.start(250);
      mediaRecorderRef.current = recorder;
      setState('recording');
    } catch (err) {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      setError('Microphone access denied');
      setState('idle');
    }
  }, []);

  const stopRecording = useCallback(async (): Promise<string> => {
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
          setState('idle');
          resolve(result.text);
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
