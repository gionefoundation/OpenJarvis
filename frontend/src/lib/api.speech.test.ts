import { describe, expect, it } from 'vitest';
import { speechRecordingFilename, transcribeAudio } from './api';

describe('speech recording uploads', () => {
  it('uses the recorded MIME type to choose the backend file extension', () => {
    expect(speechRecordingFilename('audio/webm;codecs=opus')).toBe('recording.webm');
    expect(speechRecordingFilename('audio/ogg;codecs=opus')).toBe('recording.ogg');
    expect(speechRecordingFilename('audio/mp4')).toBe('recording.m4a');
    expect(speechRecordingFilename('audio/wav')).toBe('recording.wav');
  });

  it('rejects empty blobs locally instead of sending a doomed upload', async () => {
    await expect(transcribeAudio(new Blob([]))).rejects.toThrow(
      'No microphone audio was captured',
    );
  });
});
