export type LibVariant = 'default' | 'wasm'

export type MessagePart = {
  type: string
  text?: string
  image_url?: { url?: string }
  input_audio?: { format: string; data?: string; url?: string }
  /**
   * A video: a URL (it must allow CORS when cross-origin), a `data:video/`
   * URL or a `Blob`. The browser decodes it on the page, so `completion()` /
   * `tokenize()` must be called from the page, not from a Worker. Frames are
   * sampled at 4 fps (less for a video longer than 64 seconds) and the model
   * picks from them; the soundtrack is not used.
   */
  video_url?: { url?: string | Blob }
} & Record<string, any>

export type ChatMessage = {
  role: string
  content?: string | MessagePart[]
}

export type CompletionResponseFormat = {
  type: 'text' | 'json_object' | 'json_schema'
  json_schema?: {
    strict?: boolean
    schema: Record<string, any>
  }
  schema?: Record<string, any>
}

export type Tool = {
  type: 'function'
  function: {
    name: string
    description: string
    parameters: Record<string, any>
  }
}

export type ToolCall = {
  type: 'function'
  function: {
    name: string
    arguments: string
  }
  id?: string
}

export type LlamaModelSource =
  | string
  | Blob
  | ArrayBuffer
  | ArrayBufferView

export type LlamaMediaSource = LlamaModelSource

export type LlamaKvCacheType =
  | 'f16'
  | 'f32'
  | 'q8_0'
  | 'q4_0'
  | 'q4_1'
  | 'iq4_nl'
  | 'q5_0'
  | 'q5_1'

export type LlamaDownloadProgress = {
  progress: number
  source?: 'network' | 'cache' | 'memory' | 'buffer'
  cached?: boolean
  url?: string
  bytesLoaded?: number
  bytesTotal?: number
  sourceProgress?: number
  sourceIndex?: number
  sourceCount?: number
}

export type LlamaModelOptions = {
  model: LlamaModelSource | LlamaModelSource[]
  model_draft?: LlamaModelSource
  draft_model?: LlamaModelSource
  chat_template?: string
  embedding?: boolean
  embd_normalize?: number
  pooling_type?: 'none' | 'mean' | 'cls' | 'last' | 'rank'
  n_ctx?: number
  n_batch?: number
  n_ubatch?: number
  n_parallel?: number
  n_threads?: number
  n_gpu_layers?: number
  flash_attn_type?: 'auto' | 'on' | 'off'
  flash_attn?: boolean
  cache_type_k?: LlamaKvCacheType
  cache_type_v?: LlamaKvCacheType
  ctx_shift?: boolean
  kv_unified?: boolean
  swa_full?: boolean
  /**
   * Memory budget (MiB) for the cross-turn KV prefix cache on recurrent/hybrid
   * models. 0 disables it; no-op on pure-attention models. Default 160.
   */
  state_cache_budget_mb?: number
  /**
   * Max snapshots to keep (secondary cap; the byte budget is primary).
   * 0 = no count cap. Default 8.
   */
  state_cache_max_checkpoints?: number
  use_mmap?: boolean
  /**
   * Read tensors llama.cpp marks lazy (e.g. Gemma 4 per-layer embeddings) from
   * the file on demand. `auto` (llama.cpp default) does it only for tensors
   * over 4 GiB. Requires mmap. Default: `auto`
   */
  lazy_mode?: 'on' | 'auto' | 'off'
  vocab_only?: boolean
  rope_freq_base?: number
  rope_freq_scale?: number
  speculative?: LlamaSpeculativeOptions | SpeculativeType | boolean
  spec_type?: SpeculativeType | SpeculativeType[]
  spec_draft_n_max?: number
  spec_draft_n_min?: number
  spec_draft_p_min?: number
  spec_draft_p_split?: number
  spec_draft_n_gpu_layers?: number
  spec_draft_cache_type_k?: LlamaKvCacheType
  spec_draft_cache_type_v?: LlamaKvCacheType
  lib_variant?: LibVariant
  wasm?: {
    jsPath?: string
    wasmPath?: string
    webgpu?: boolean
    worker?: boolean
    workerPath?: string
    threads?: boolean
    maxThreads?: number
    cacheDownloads?: boolean
    cacheName?: string
    module?: any
    moduleFactory?: (options?: Record<string, any>) => Promise<any>
    moduleOptions?: Record<string, any>
  }
}

export type LlamaCompletionOptions = {
  messages?: ChatMessage[]
  jinja?: boolean
  reasoning_format?: 'none' | 'auto' | 'deepseek'
  chat_template?: string
  force_pure_content?: boolean
  response_format?: CompletionResponseFormat
  tools?: Tool[]
  parallel_tool_calls?: boolean
  tool_choice?: string
  now?: string | number
  chat_template_kwargs?: Record<string, string | boolean | number>
  enable_thinking?: boolean
  thinking_forced_open?: boolean
  thinking_budget_tokens?: number
  thinking_budget_message?: string
  thinking_start_tag?: string
  thinking_end_tag?: string
  add_generation_prompt?: boolean
  generation_prompt?: string
  chat_format?: number
  chat_parser?: string
  prompt?: string
  prefill_text?: string
  media_paths?: LlamaMediaSource | LlamaMediaSource[]
  temperature?: number
  /**
   * Dynamic temperature: the final temperature is between
   * `max(0, temperature - dynatemp_range)` and `temperature + dynatemp_range`,
   * depending on the entropy of the candidates. Default: `0`, disabled.
   */
  dynatemp_range?: number
  /** How the entropy maps to the dynamic temperature. Default: `1` */
  dynatemp_exponent?: number
  top_k?: number
  top_p?: number
  min_p?: number
  mirostat?: number
  mirostat_tau?: number
  mirostat_eta?: number
  penalty_last_n?: number
  penalty_repeat?: number
  penalty_freq?: number
  penalty_present?: number
  typ_p?: number
  typical_p?: number
  xtc_threshold?: number
  xtc_probability?: number
  dry_multiplier?: number
  dry_base?: number
  dry_allowed_length?: number
  dry_penalty_last_n?: number
  dry_sequence_breakers?: string[]
  top_n_sigma?: number
  n_predict?: number
  /**
   * Number of tokens from the start of the prompt to keep when the context is full:
   * an over-long prompt is truncated after them, and with `ctx_shift` on, a context shift
   * during generation discards tokens after them. Use it to keep a system prompt.
   * Capped at `n_ctx - 4`. Default: `0`
   */
  n_keep?: number
  max_length?: number
  max_tokens?: number
  seed?: number
  stop?: string[]
  grammar?: string
  grammar_lazy?: boolean
  grammar_from_chat_template?: boolean
  grammar_triggers?: { type: number; value: string; token?: number }[]
  preserved_tokens?: string[]
  json_schema?: string
  logit_bias?: number[][]
  ignore_eos?: boolean
  n_probs?: number
  speculative?: LlamaSpeculativeOptions | SpeculativeType | boolean
  spec_type?: SpeculativeType | SpeculativeType[]
  spec_draft_n_max?: number
  spec_draft_n_min?: number
  spec_draft_p_min?: number
  spec_draft_p_split?: number
}

export type SpeculativeType = 'none' | 'draft-mtp' | 'draft-simple' | 'mtp'

export type LlamaSpeculativeOptions = {
  enabled?: boolean
  type?: SpeculativeType
  types?: SpeculativeType[]
  n_max?: number
  n_min?: number
  p_min?: number
  p_split?: number
  draft?: {
    model?: LlamaModelSource
    path?: LlamaModelSource
    model_draft?: LlamaModelSource
    draft_model?: LlamaModelSource
    n_max?: number
    n_min?: number
    p_min?: number
    p_split?: number
    n_gpu_layers?: number
    cache_type_k?: LlamaKvCacheType
    cache_type_v?: LlamaKvCacheType
  }
}

export type TokenProbability = {
  tok_str: string
  prob: number
}

export type CompletionProbability = {
  content: string
  probs: TokenProbability[]
}

export type LlamaCompletionToken = {
  token: string
  content?: string
  reasoning_content?: string
  tool_calls?: ToolCall[]
  accumulated_text?: string
  completion_probabilities?: CompletionProbability[]
}

export type LlamaCompletionResult = {
  chat_format: number
  tokens_evaluated: number
  tokens_predicted: number
  draft_tokens?: number
  draft_tokens_accepted?: number
  text: string
  content?: string
  reasoning_content?: string
  tool_calls?: ToolCall[]
  completion_probabilities?: CompletionProbability[]
  truncated: boolean
  context_full: boolean
  interrupted: boolean
  stopped_eos: boolean
  stopped_words: boolean
  stopping_word: string
  stopped_limited: boolean
  timings?: Record<string, number>
}

export type LlamaParallelCompletionOptions = LlamaCompletionOptions & {
  load_state_path?: string
  save_state_path?: string
  save_prompt_state_path?: string
  load_state_size?: number
  save_state_size?: number
}

export type ParallelRequestStatus = {
  request_id: number
  type: 'completion' | 'embedding' | 'rerank' | 'decision'
  state: 'queued' | 'processing_prompt' | 'generating' | 'done'
  prompt_length: number
  tokens_generated: number
  prompt_ms: number
  generation_ms: number
  tokens_per_second: number
}

export type ParallelStatus = {
  n_parallel: number
  active_slots: number
  queued_requests: number
  requests: ParallelRequestStatus[]
}

export type LlamaParallelCompletionResult = LlamaCompletionResult & {
  requestId: number
  stopped_limit?: boolean
  stopped_word?: boolean
}

export type TokenizeResult = {
  tokens: Int32Array
  has_media: boolean
  bitmap_hashes?: string[]
  chunk_pos?: number[]
  chunk_pos_media?: number[]
}

export type ModelInfo = {
  desc: string
  nEmbd: number
  nParams: number
  size: number
  is_recurrent: boolean
  is_hybrid: boolean
  chatTemplates: Record<string, any>
  metadata: Record<string, string>
  isChatTemplateSupported: boolean
  /**
   * Set if the model is a typed decision model, see `LlamaContextWrapper.decide()`
   */
  decision?: DecisionModelInfo
}

/*
 * Typed decision models (System One).
 *
 * The request and the response follow the TypeSafe `/v1/systemone` API, the
 * same contract llama-server serves: a model answers typed questions about a
 * state in one forward pass, no token is generated.
 */

/**
 * The readout a decision model declares in `<arch>.decision.type`.
 * `system_one`: an older model that declares no type but carries a `system_one`
 * template; its readout is derived from the model, see `readout`.
 * `unknown`: the model is a decision model this build cannot serve, see `error`.
 */
export type DecisionModelType =
  | 'openjev'
  | 'lev'
  | 'kev'
  | 'nimble'
  | 'laya'
  | 'clef'
  | 'pplx-decider'
  | 'vllm-decision2'
  | 'vllm-d3'
  | 'lfm2-d1'
  | 'lfm2-d1-omni'
  | 'granite-switch'
  | 'h2o-lightning'
  | 'openbmb-minicpm-ocr-jev'
  | 'lfm3-d1'
  | 'lfm3-d1-omni'
  | 'system_one'
  | 'unknown'

/**
 * How a `system_one` model is read:
 * `letter_slot`: a causal model, every question answered from one prompt.
 * `rank_head`: a classification head scoring one prompt per option. The context
 * must be initialized with `pooling_type: 'rank'` and `embedding: true`.
 */
export type DecisionReadout = 'letter_slot' | 'rank_head'

/** Any JSON value */
export type DecisionValue =
  | string
  | number
  | boolean
  | null
  | readonly DecisionValue[]
  | { [key: string]: DecisionValue }

/** A string, an object or an array. A value that is not a string is given to the model as JSON text. */
export type DecisionContent =
  | string
  | readonly DecisionValue[]
  | { [key: string]: DecisionValue }

export type DecisionModelInfo = {
  type: DecisionModelType
  /** Most options a `choice` question can have */
  nOptionsMax: number
  /**
   * The prompt has a place for images (multimodal still has to be initialized).
   * For a model read from its label logits (openjev, lev, nimble, ...) this
   * follows from its template: a template that writes `images` takes them.
   */
  imageInput: boolean
  /** The prompt has a place for an audio clip (multimodal still has to be initialized) */
  audioInput: boolean
  /** If false, `completion()` rejects: the model only answers decisions (clef, for one) */
  textGeneration: boolean
  /** Only for `system_one` models */
  readout?: DecisionReadout
  /** Why the model cannot be used, when `type` is `unknown` */
  error?: string
}

export type DecisionChoiceQuestion<K extends string = string> = {
  type: 'choice'
  instructions: DecisionContent
  /**
   * Maps each option to its description, in the order the options are shown.
   * That is the order JavaScript enumerates the keys in: keys that are whole
   * numbers (`'1'`, `'10'`) come first, in ascending order, wherever they were
   * written. Give such options a prefix (`'n1'`) to keep them where they are.
   */
  criteria: { [key in K]: string | null }
}

export type DecisionScoreQuestion = {
  type: 'score'
  instructions: DecisionContent
  /**
   * 2 to 10 level descriptions, lowest level first.
   * `h2o-lightning` takes 1 level up to its number of labels.
   */
  criteria: readonly string[]
}

export type DecisionNoulQuestion = {
  type: 'noul'
  instructions: DecisionContent
  /** `lfm2-d1-omni` and `h2o-lightning` also take the descriptions under `yes` and `no` */
  criteria?: {
    true?: string | null
    false?: string | null
    yes?: string | null
    no?: string | null
  }
}

export type DecisionQuestion =
  | DecisionChoiceQuestion
  | DecisionScoreQuestion
  | DecisionNoulQuestion

/**
 * `h2o-lightning` accepts a question with no `instructions` and no `type`
 * (its template has defaults). `openbmb-minicpm-ocr-jev` answers exactly one
 * question and takes no `instructions`: the task is part of its prompt.
 */
export type DecisionQuestions = Record<string, DecisionQuestion>

export type DecisionRequest<
  Q extends DecisionQuestions = DecisionQuestions,
  I = string,
> = {
  /**
   * The content to evaluate. A state made of chat messages (an array of
   * messages, or an object with a `messages` array) may carry `image_url`
   * and `input_audio` parts, they are taken as media and removed from the state
   * (in the browser, use data URLs there, or the `files` field for other sources).
   * For a `system_one` model the state may also be a list of content parts
   * (`{ type: 'text', text }`, `{ type: 'image_url', image_url: { url } }`):
   * the text is joined and each image stays where it is.
   * `lfm3-d1` and `lfm3-d1-omni` also take `video_url` parts (a URL or a
   * `Blob`), or a video in `files`, and see the frames of the video without
   * its soundtrack. The browser decodes it on the page, so `decide()` must
   * then be called from the page, not from a Worker.
   * `lfm2-d1`, `lfm2-d1-omni`, `lfm3-d1`, `lfm3-d1-omni` and `vllm-d3` take
   * `null`, to ask about the media only. For `openbmb-minicpm-ocr-jev` the
   * state is the OCR text and `files` must be exactly 2 images.
   */
  state: DecisionContent | null
  questions: Q
  /**
   * Images, or audio clips for a model with `audioInput`. Needs
   * `initMultimodal()`. All media go before the state, these first.
   * `lfm2-d1-omni` takes images or one audio clip, not both.
   */
  files?: I[]
  /** Alias of `files` */
  images?: I[]
}

export type DecisionChoiceAnswer<K extends string = string> = {
  type: 'choice'
  /** The option with the highest probability. */
  choice: K
  /**
   * Option to its probability, they sum to 1.
   * Look an option up by its key: the key order is not guaranteed.
   */
  probabilities: { [key in K]: number }
  /** 0 when all options are equally likely, 1 when one option has all the mass. */
  confidence: number
}

export type DecisionScoreAnswer = {
  type: 'score'
  /**
   * The expected level index, weighted by probability. Can be between two levels.
   * `lfm3-d1` and `lfm3-d1-omni` answer the median level, a whole number.
   */
  score: number
  /** Level index to its description. */
  legend: Record<string, string>
  /** Level index to its probability, they sum to 1. */
  probabilities: Record<string, number>
  confidence: number
}

export type DecisionNoulAnswer = {
  type: 'noul'
  /** The probability that the answer is true. */
  noul: number
}

export type DecisionAnswer =
  | DecisionChoiceAnswer
  | DecisionScoreAnswer
  | DecisionNoulAnswer

/** The answer type of a question type, choice keys included. */
export type DecisionAnswerOf<Q extends DecisionQuestion> =
  Q extends DecisionChoiceQuestion<infer K>
    ? DecisionChoiceAnswer<K>
    : Q extends DecisionScoreQuestion
    ? DecisionScoreAnswer
    : DecisionNoulAnswer

export type DecisionResult<Q extends DecisionQuestions = DecisionQuestions> = {
  /** `general.name` of the model, or its file name if it has none */
  model: string
  answers: { [id in keyof Q]: DecisionAnswerOf<Q[id]> }
  usage: {
    /** Prompt tokens of all the questions */
    input_tokens: number
    /** Always 0 */
    output_tokens: number
  }
}

export type FormattedChatResult =
  | {
      type: 'llama-chat'
      prompt: string
      has_media: boolean
      media_paths?: string[]
    }
  | ({
      type: 'jinja'
      has_media: boolean
      media_paths?: string[]
    } & Record<string, any>)

/** How a context transcribes speech, from `getASRCapabilities()`. */
export type ASRCapabilities = {
  /**
   * Longest audio, in seconds, one request takes; longer audio is rejected
   * and is the caller's to split. 0 when any length works.
   */
  maxSegmentSeconds: number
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
  /** The audio as staged in the runtime's virtual filesystem */
  media_paths: string[]
}

export type LoraAdapter = {
  path: string
  scaled: number
}

export type BenchResult = {
  nKvMax: number
  nBatch: number
  nUBatch: number
  flashAttn: number
  isPpShared: boolean
  nGpuLayers: number
  nThreads: number
  nThreadsBatch: number
  pp: number
  tg: number
  pl: number
  nKv: number
  tPp: number
  speedPp: number
  tTg: number
  speedTg: number
  t: number
  speed: number
}

export declare class LlamaParallelAPI {
  enable(config?: { n_parallel?: number; n_batch?: number }): Promise<boolean>
  disable(): void
  configure(config?: { n_parallel?: number; n_batch?: number }): Promise<boolean>
  completion(
    options: LlamaParallelCompletionOptions,
    onToken?: (
      requestId: number,
      token: LlamaCompletionToken & { requestId: number },
    ) => void,
  ): Promise<{
    requestId: number
    promise: Promise<LlamaParallelCompletionResult>
    stop: () => void
  }>
  embedding(
    text: string,
    params?: { embd_normalize?: number },
  ): Promise<{
    requestId: number
    promise: Promise<{ embedding: number[] }>
  }>
  rerank(
    query: string,
    documents: string[],
    params?: Record<string, any>,
  ): Promise<{
    requestId: number
    promise: Promise<Array<{ index: number; score: number; document: string }>>
  }>
  /**
   * Queue a decision request, see `LlamaContextWrapper.decide()`.
   * The requests run one after another in the browser.
   */
  decide<const Q extends DecisionQuestions>(
    request: DecisionRequest<Q, LlamaMediaSource>,
  ): Promise<{
    requestId: number
    promise: Promise<DecisionResult<Q>>
    stop: () => void
  }>
  cancelRequest(requestId: number): void
  isEnabled(): boolean
  getStatus(): ParallelStatus
  subscribeToStatus(callback: (status: ParallelStatus) => void): {
    remove: () => void
  }
  subscribeStatus(callback: (status: ParallelStatus) => void): { remove: () => void }
}

export declare class LlamaContextWrapper {
  isWorkerRuntime: boolean
  parallel: LlamaParallelAPI
  getSystemInfo(): string
  getModelInfo(): ModelInfo
  getUsedDevices(): string[]
  isJinjaSupported(): boolean
  isLlamaChatSupported(): boolean
  getFormattedChat(
    messages: ChatMessage[],
    template?: string,
    params?: Record<string, any>,
  ): FormattedChatResult
  getFormattedChatAsync(
    messages: ChatMessage[],
    template?: string,
    params?: Record<string, any>,
  ): Promise<FormattedChatResult>
  completion(
    options: LlamaCompletionOptions,
    callback?: (token: LlamaCompletionToken) => void,
  ): Promise<LlamaCompletionResult>
  stopCompletion(): void
  tokenize(
    text: string,
    params?: { media_paths?: LlamaMediaSource | LlamaMediaSource[] },
  ): Promise<TokenizeResult>
  detokenize(tokens: number[] | Int32Array): Promise<string>
  embedding(
    text: string,
    params?: { embd_normalize?: number },
  ): Promise<{ embedding: number[] }>
  rerank(
    query: string,
    documents: string[],
    params?: Record<string, any>,
  ): Promise<Array<{ index: number; score: number; document: string }>>
  /**
   * Answer typed questions about a state with a decision model
   * (see `getModelInfo().decision`), in the shape of the TypeSafe
   * `/v1/systemone` API. Each answer is read from one forward pass, no token
   * is generated. The cached prompt of `completion()` is dropped.
   */
  decide<const Q extends DecisionQuestions>(
    request: DecisionRequest<Q, LlamaMediaSource>,
  ): Promise<DecisionResult<Q>>
  saveSession(): Promise<ArrayBuffer>
  loadSession(source: string | Blob | ArrayBuffer | ArrayBufferView): Promise<void>
  release(): Promise<void>
  applyLoraAdapters(adapters: LoraAdapter[]): void
  removeLoraAdapters(): void
  getLoadedLoraAdapters(): LoraAdapter[]
  initMultimodal(options: {
    path: LlamaModelSource
    use_gpu?: boolean
    image_min_tokens?: number
    image_max_tokens?: number
  }): Promise<boolean>
  isMultimodalEnabled(): boolean
  releaseMultimodal(): void
  getMultimodalSupport(): {
    vision: boolean
    audio: boolean
  }
  /**
   * How this context transcribes speech; needs an audio projector
   * (`initMultimodal`). Rejects when audio input is not enabled.
   */
  getASRCapabilities(): Promise<ASRCapabilities>
  /**
   * Format a speech-to-text request (e.g. Qwen3-ASR, Cohere Transcribe) for
   * `completion()` / `parallel.completion()`, the way llama.cpp's server
   * `/v1/audio/transcriptions` builds it from the model's ASR preset:
   *
   * ```ts
   * const { completionParams } = await ctx.getFormattedASRCompletion({ audio })
   * const { content } = await ctx.completion({ ...completionParams, temperature: 0 })
   * ```
   *
   * The result's `content` is the transcript; what the model reports besides
   * it (e.g. Qwen3-ASR's detected language) is in `reasoning_content`. Some
   * models start the transcript with a space; trim it if needed.
   *
   * Long audio on an encoder-decoder model is the caller's to split, see
   * `getASRCapabilities().maxSegmentSeconds`.
   *
   * - `audio` — a URL, `data:` URI, `Blob`, `ArrayBuffer` or typed array (wav / mp3).
   * - `language` — language code, e.g. `'en'`; models that detect the
   *   language ignore it or take it as a hint.
   * - `prompt` — context such as names and terms for models that take it;
   *   for the others, it replaces the model's default instruction. Cohere
   *   Transcribe takes neither and ignores it.
   */
  getFormattedASRCompletion(options: {
    audio: LlamaMediaSource
    language?: string
    prompt?: string
  }): Promise<{
    prompt: string
    media_paths: string[]
    completionParams: ASRCompletionParams
  }>
  clearCache(clearData?: boolean): void
  bench(pp: number, tg: number, pl: number, nr: number): Promise<BenchResult>
}

export declare const WASM_MODEL_SIZE_LIMIT: number
export declare const WASM_DOWNLOAD_CACHE_NAME: string
export declare const WASM_CONFIG_PATHS: {
  js: string
  wasm: string
  threadsJs: string
  threadsWasm: string
  webgpuJs: string
  webgpuWasm: string
  worker: string
}
export declare function isWebGpuSupported(): boolean
export declare function isWasmWorkerSupported(): boolean
export declare function isWasmThreadsSupported(): boolean
export declare function isWasmDownloadCacheSupported(): boolean
export declare function clearWasmDownloadCache(cacheName?: string): Promise<boolean>

export declare function initLlama(options?: Record<string, any>): Promise<any>
export declare function loadModel(
  options: LlamaModelOptions,
  onProgress?: (progress: number, detail?: LlamaDownloadProgress) => void,
): Promise<LlamaContextWrapper>
export declare function loadLlamaModelInfo(
  model: LlamaModelSource | LlamaModelSource[],
  options?: Partial<LlamaModelOptions>,
): Promise<Record<string, string>>
export declare function getBackendDevicesInfo(): Promise<any[]>
export declare function toggleNativeLog(enable: boolean): Promise<void>
export declare function addNativeLogListener(
  listener: (level: string, text: string) => void,
): { remove: () => void }
export declare function isLibVariantAvailable(variant?: LibVariant): Promise<boolean>
export declare const BuildInfo: { number: string; commit: string }
export declare const createWasmLlama: typeof initLlama
export declare function isNativeLogEnabled(): boolean

declare const defaultExport: {
  initLlama: typeof initLlama
  loadModel: typeof loadModel
  loadLlamaModelInfo: typeof loadLlamaModelInfo
  getBackendDevicesInfo: typeof getBackendDevicesInfo
  toggleNativeLog: typeof toggleNativeLog
  addNativeLogListener: typeof addNativeLogListener
  clearWasmDownloadCache: typeof clearWasmDownloadCache
  isLibVariantAvailable: typeof isLibVariantAvailable
  isNativeLogEnabled: typeof isNativeLogEnabled
  isWebGpuSupported: typeof isWebGpuSupported
  isWasmWorkerSupported: typeof isWasmWorkerSupported
  isWasmThreadsSupported: typeof isWasmThreadsSupported
  isWasmDownloadCacheSupported: typeof isWasmDownloadCacheSupported
  BuildInfo: typeof BuildInfo
}

export default defaultExport
