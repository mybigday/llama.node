import type { LlamaCompletionOptions } from './binding'

/** How a context transcribes speech, from `getASRCapabilities()`. */
export type ASRCapabilities = {
  /**
   * Longest audio, in seconds, one request takes; longer audio is rejected
   * and is the caller's to split. 0 when any length works (e.g. Qwen3-ASR;
   * Cohere Transcribe takes 35 s).
   */
  maxSegmentSeconds: number
}

/** The transcription prompt of the model, from llama.cpp's ASR presets. */
export type NativeASRPrompt = {
  system: string
  user: string
  /** The audio goes before the user text */
  media_first: boolean
}

/**
 * The `completion()` parameters a transcription needs, as
 * `getFormattedASRCompletion` reports them. Sampling and `n_predict` are the
 * caller's.
 */
export type ASRCompletionParams = Pick<
  LlamaCompletionOptions,
  | 'chat_format'
  | 'chat_parser'
  | 'reasoning_format'
  | 'generation_prompt'
  | 'thinking_forced_open'
  | 'thinking_start_tag'
  | 'thinking_end_tag'
  | 'grammar'
  | 'grammar_lazy'
  | 'grammar_from_chat_template'
  | 'grammar_triggers'
  | 'preserved_tokens'
  | 'stop'
> & {
  prompt: string
  media_paths: string[]
}
