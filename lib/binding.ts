import path from 'path'
import type {
  TTSCapabilities,
  TTSCompletionParams,
  TTSSpeakerInfo,
} from './tts'
import type { ASRCapabilities, NativeASRPrompt } from './asr'

export type NativeTTSCapabilities = TTSCapabilities

export type MessagePart = {
  type: string
  text?: string
  image_url?: {
    url?: string
  }
  input_audio?: {
    format: string
    data?: string
    url?: string
  }
  /**
   * A video file (path, `file://` URL or base64 `data:video/` URL), decoded
   * by AVFoundation. macOS only: not supported on Linux and Windows yet. The
   * model sees its frames, sampled as the model expects, or at 4 fps for a
   * model without video support of its own.
   */
  video_url?: {
    url?: string
  }
} & Record<string, any>

export type ChatMessage = {
  role: string
  content?: string | MessagePart[]
}

export type LlamaKvCacheType =
  | 'f16'
  | 'f32'
  | 'q8_0'
  | 'q4_0'
  | 'q4_1'
  | 'iq4_nl'
  | 'q5_0'
  | 'q5_1'

export type LlamaModelOptions = {
  model: string
  /**
   * Optional separate draft model path for MTP/speculative decoding.
   * Leave unset for embedded MTP models.
   */
  model_draft?: string
  /**
   * Alias for model_draft.
   */
  draft_model?: string
  chat_template?: string
  embedding?: boolean
  embd_normalize?: number
  pooling_type?: 'none' | 'mean' | 'cls' | 'last' | 'rank'
  n_ctx?: number
  n_batch?: number
  n_ubatch?: number
  /**
   * CPU affinity mask
   * Example: '0xfc'
   */
  cpu_mask?: string
  cpu_strict?: boolean
  /**
   * Number of parallel sequences to support (sets n_seq_max).
   * This determines the maximum number of parallel slots that can be used.
   * Default: 8
   */
  n_parallel?: number
  n_threads?: number
  n_gpu_layers?: number
  flash_attn_type?: 'auto' | 'on' | 'off'
  flash_attn?: boolean // Deprecated: use flash_attn_type instead
  cache_type_k?: LlamaKvCacheType
  cache_type_v?: LlamaKvCacheType
  /**
   * Enable context shifting to handle prompts larger than context size
   */
  ctx_shift?: boolean
  /**
   * Use a unified buffer across the input sequences when computing the attention.
   * Try to disable when n_seq_max > 1 for improved performance when the sequences do not share a large prefix.
   */
  kv_unified?: boolean
  /**
   * Use full-size SWA cache (https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
   */
  swa_full?: boolean
  /**
   * Number of layers to keep MoE weights on CPU
   */
  n_cpu_moe?: number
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
  /**
   * List of device names to use for offloading
   * Device names can be obtained from getBackendDevicesInfo()
   * Example: ['Metal', 'BLAS', 'CPU']
   */
  devices?: string[]
  /**
   * Fraction of the model to offload to each GPU, as a list of proportions
   * (e.g. `[3, 1]`) or a comma-separated string (e.g. `'3,1'`).
   * Same as the llama.cpp `--tensor-split` argument.
   */
  tensor_split?: number[] | string
  /**
   * How to split the model across multiple GPUs. Same as the llama.cpp `--split-mode` argument.
   * - `none`: use one GPU only (see `main_gpu`)
   * - `layer` (default): split layers and KV across GPUs (pipelined)
   * - `row`: split weights across GPUs by rows (parallelized)
   * - `tensor`: split weights and KV across GPUs (parallelized, experimental)
   */
  split_mode?: 'none' | 'layer' | 'row' | 'tensor'
  /**
   * The GPU used for the entire model when `split_mode` is `none`,
   * otherwise the GPU used for scratch and small tensors.
   * Same as the llama.cpp `--main-gpu` argument. Default: 0
   */
  main_gpu?: number
  use_mlock?: boolean
  use_mmap?: boolean
  /**
   * Read tensors llama.cpp marks lazy (e.g. Gemma 4 per-layer embeddings) from
   * the file on demand. `auto` (llama.cpp default) does it only for tensors
   * over 4 GiB. Requires mmap. Default: `auto`
   */
  lazy_mode?: 'on' | 'auto' | 'off'
  vocab_only?: boolean
  /**
   * Disable extra buffer types for weight repacking.
   * Reduces memory usage at the cost of slower prompt processing.
   * Default: false
   */
  no_extra_bufts?: boolean
  lora?: string
  lora_scaled?: number
  lora_list?: { path: string; scaled: number }[]
  /**
   * RoPE base frequency, use 0 to use model default (recommended)
   */
  rope_freq_base?: number
  /**
   * RoPE frequency scaling factor, use 0 to use model default (recommended)
   */
  rope_freq_scale?: number
  /**
   * Enable speculative decoding support at context creation time.
   * MTP on recurrent/hybrid models must be enabled here so llama.cpp can
   * allocate recurrent-state rollback slots.
   */
  speculative?: LlamaSpeculativeOptions | SpeculativeType | boolean
  spec_type?: SpeculativeType | SpeculativeType[]
  spec_draft_n_max?: number
  spec_draft_n_min?: number
  spec_draft_p_min?: number
  spec_draft_p_split?: number
  spec_draft_n_gpu_layers?: number
  spec_draft_cache_type_k?: LlamaKvCacheType
  spec_draft_cache_type_v?: LlamaKvCacheType
}

export type CompletionResponseFormat = {
  type: 'text' | 'json_object' | 'json_schema'
  json_schema?: {
    strict?: boolean
    schema: Record<string, any>
  }
  schema?: Record<string, any> // for json_object type
}

export type SpeculativeType =
  | 'none'
  | 'draft-mtp'
  /**
   * Classic standalone draft model (a separate, vocab-compatible GGUF).
   * Requires a draft model path; recurrent/hybrid models are not supported yet.
   */
  | 'draft-simple'
  /**
   * Alias for draft-mtp.
   */
  | 'mtp'

export type LlamaSpeculativeOptions = {
  enabled?: boolean
  type?: SpeculativeType
  types?: SpeculativeType[]
  n_max?: number
  n_min?: number
  p_min?: number
  p_split?: number
  draft?: {
    /**
     * Optional separate draft model path for MTP/speculative decoding.
     * When omitted, MTP uses the loaded target model's embedded draft layers.
     * Required for draft-simple.
     */
    model?: string
    path?: string
    model_draft?: string
    draft_model?: string
    n_max?: number
    n_min?: number
    p_min?: number
    p_split?: number
    n_gpu_layers?: number
    cache_type_k?: LlamaKvCacheType
    cache_type_v?: LlamaKvCacheType
  }
}

export type LlamaCompletionOptions = {
  messages?: ChatMessage[]
  jinja?: boolean
  reasoning_format?: 'none' | 'auto' | 'deepseek'
  chat_template?: string
  /**
   * When enabled, forces the chat parser to treat the entire model output as
   * plain content, skipping separate parsing of reasoning tokens and tool calls.
   * Also bypasses jinja template validation so templates that only accept typed
   * content (e.g. TranslateGemma) are not rejected during capability detection.
   */
  force_pure_content?: boolean
  response_format?: CompletionResponseFormat
  tools?: Tool[]
  parallel_tool_calls?: boolean
  tool_choice?: string
  now?: string | number
  chat_template_kwargs?: Record<string, string | boolean | number>
  enable_thinking?: boolean
  thinking_forced_open?: boolean
  /**
   * Maximum number of tokens allowed inside a thinking block before forcing it to close.
   * Only applies when thinking tags are available.
   */
  thinking_budget_tokens?: number
  /**
   * Message injected before the thinking end tag when the thinking budget is exhausted.
   */
  thinking_budget_message?: string
  /**
   * Thinking start tag returned by getFormattedChat.
   * Only needed when you manually pass a preformatted prompt to completion().
   */
  thinking_start_tag?: string
  /**
   * Thinking end tag returned by getFormattedChat.
   * Only needed when you manually pass a preformatted prompt to completion().
   */
  thinking_end_tag?: string
  /**
   * Assistant generation prompt returned by jinja chat formatting.
   * Used for PEG chat parsing and grammar prefill.
   */
  generation_prompt?: string
  /**
   * Chat format returned by getFormattedChat.
   * Only needed when you manually pass a preformatted prompt to completion().
   */
  chat_format?: number
  /** Serialized PEG parser for chat output parsing (required for PEG format types) */
  chat_parser?: string
  prompt?: string
  /**
   * Text to prefill the response with.
   * This text will be added to the beginning of the generated response.
   */
  prefill_text?: string
  /**
   * Sampling options default to the model GGUF's `general.sampling.*` values
   * when it has them (TTS backbones carry their tuned sampling there), else
   * to llama.node's defaults.
   */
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
  /** Last n tokens to penalize. Default: `64`; `0` (or a negative value) disables it. */
  penalty_last_n?: number
  penalty_repeat?: number
  penalty_freq?: number
  penalty_present?: number
  typ_p?: number
  xtc_threshold?: number
  xtc_probability?: number
  dry_multiplier?: number
  dry_base?: number
  dry_allowed_length?: number
  /** Tokens to scan for DRY repetitions. Default: `0`; `0` (or a negative value) disables it. */
  dry_penalty_last_n?: number
  dry_sequence_breakers?: string[]
  top_n_sigma?: number
  n_predict?: number
  /**
   * Minimum number of tokens to predict before the generation may end; counts like `n_predict`.
   * Stop words still end it. Default: `-1`, no minimum.
   */
  n_min_predict?: number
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
  /**
   * Set when `grammar` comes from getFormattedChat, which starts at
   * `generation_prompt`. Ignored with `messages`. Default: false
   */
  grammar_from_chat_template?: boolean
  grammar_triggers?: { type: number; value: string; token?: number }[]
  preserved_tokens?: string[]
  json_schema?: string
  /**
   * `[[token, bias | false], ...]` (`false`: never sampled), or a `Float32Array`
   * of exactly `n_vocab` entries, one bias per token id (`0`: none,
   * `-Infinity`: never sampled) — the form for large tables.
   */
  logit_bias?: Array<Array<number | false>> | Float32Array
  /**
   * Sampler order, as llama.cpp's `--samplers` (`"penalties;dry;top_k;top_p;min_p;temperature"`
   * or an array of names). Default: the model's `general.sampling.sequence`, else llama.cpp's order.
   */
  samplers?: string | string[]
  ignore_eos?: boolean
  /**
   * Path(s) to media file(s) to process before generating text.
   * When provided, the media will be processed and added to the context.
   * Requires multimodal support to be enabled via initMultimodal.
   * Supports both file paths and base64 data URLs.
   */
  media_paths?: string | string[]
  /**
   * Output the backbone's hidden states during generation (TTS models that
   * read them, see `getFormattedAudioCompletion().completionParams`). Also
   * allows an empty prompt.
   */
  embedding?: boolean
  /**
   * TTS voice from the native speaker registry (`LlamaSpeaker.id`) that fills
   * the prompt's voice markers. -1 or omitted means none.
   */
  speakerId?: number
  /** TTS builtin voice name of the codec (`builtinVoices`). */
  voice?: string
  /**
   * Number of top token probabilities to return for each generated token.
   * When > 0, completion_probabilities will be included in streaming callbacks and final result.
   */
  n_probs?: number
  /**
   * Per-completion speculative decoding override. For MTP on recurrent/hybrid
   * models, load the model with matching MTP options first.
   */
  speculative?: LlamaSpeculativeOptions | SpeculativeType | boolean
  spec_type?: SpeculativeType | SpeculativeType[]
  spec_draft_n_max?: number
  spec_draft_n_min?: number
  spec_draft_p_min?: number
  spec_draft_p_split?: number
}

/**
 * Parameters for parallel completion requests (queueCompletion).
 * Extends LlamaCompletionOptions with parallel-mode specific options.
 */
export type LlamaParallelCompletionOptions = LlamaCompletionOptions & {
  /**
   * File path to load session state from before processing.
   * This allows you to resume from a previously saved completion state.
   * Use with `save_state_path` to enable conversation continuity across requests.
   * Example: `'/path/to/session.bin'` or `'file:///path/to/session.bin'`
   */
  load_state_path?: string

  /**
   * File path to save session state to after completion.
   * The session state will be saved to this file path when the completion finishes.
   * You can then pass this path to `load_state_path` in a subsequent request to resume.
   * For multimodal conversations a `<path>.meta` sidecar file is written next
   * to the state file (media identity); keep the two files together.
   * Example: `'/path/to/session.bin'` or `'file:///path/to/session.bin'`
   */
  save_state_path?: string

  /**
   * File path to save prompt-only state to after prompt processing.
   * Useful for fast prompt reuse (especially for recurrent/hybrid models).
   * Example: `'/path/to/prompt_state.bin'` or `'file:///path/to/prompt_state.bin'`
   */
  save_prompt_state_path?: string

  /**
   * Number of tokens to load when loading state.
   * If not specified or <= 0, all tokens from the state file will be loaded.
   * Use this to limit how much of a saved state is restored.
   * Example: `512` to load only the first 512 tokens from the state file
   */
  load_state_size?: number

  /**
   * Number of tokens to save when saving session state.
   * If not specified or <= 0, all tokens will be saved.
   * Use this to limit the size of saved session files.
   * Example: `512` to save only the last 512 tokens
   */
  save_state_size?: number
}

export type TokenProbability = {
  tok_str: string
  prob: number
}

export type CompletionProbability = {
  content: string
  probs: TokenProbability[]
}

export type LlamaCompletionResult = {
  text: string
  reasoning_content?: string
  content?: string
  chat_format: number
  tokens_predicted: number
  tokens_evaluated: number
  draft_tokens?: number
  draft_tokens_accepted?: number
  truncated: boolean
  context_full: boolean
  interrupted: boolean
  /** Text-to-speech: the generated codec codes, frame-major (for `decodeAudioTokens`). */
  audio_tokens?: Array<number>
  /** Text-to-speech: the generated latents, frame-major (for `decodeAudioLatents`). */
  audio_latents?: Array<number>
  /** Hidden states captured with `embedding: true`, frame-major [n * embedding_dim]. */
  embeddings?: Float32Array
  embedding_dim?: number
  completion_probabilities?: CompletionProbability[]
  timings: {
    prompt_n: number
    prompt_ms: number
    prompt_per_token_ms: number
    prompt_per_second: number
    predicted_n: number
    predicted_ms: number
    predicted_per_token_ms: number
    predicted_per_second: number
  }
}

export type LlamaCompletionToken = {
  token: string
  content?: string
  reasoning_content?: string
  tool_calls?: ToolCall[]
  accumulated_text?: string
  completion_probabilities?: CompletionProbability[]
}

/**
 * Result from a parallel completion request (queueCompletion callback).
 * Extends the basic completion result with per-slot timing information.
 */
export type LlamaParallelCompletionResult = {
  requestId: number
  text: string
  reasoning_content?: string
  content?: string
  tool_calls?: ToolCall[]
  chat_format: number
  stopped_eos: boolean
  stopped_limit: boolean
  stopped_word: boolean
  context_full: boolean
  tokens_evaluated: number
  tokens_predicted: number
  draft_tokens?: number
  draft_tokens_accepted?: number
  timings: {
    cache_n: number
    prompt_n: number
    prompt_ms: number
    prompt_per_token_ms: number
    prompt_per_second: number
    predicted_n: number
    predicted_ms: number
    predicted_per_token_ms: number
    predicted_per_second: number
  }
}

export type TokenizeResult = {
  tokens: Int32Array
  has_media: boolean
  bitmap_hashes: string[]
  chunk_pos: number[]
  chunk_pos_media: number[]
}

export type EmbeddingResult = {
  embedding: Float32Array
}

export type RerankParams = {
  normalize?: number
}

export type RerankResult = {
  score: number
  index: number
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

export type DecisionRequest<Q extends DecisionQuestions = DecisionQuestions> = {
  /**
   * The content to evaluate. A state made of chat messages (an array of
   * messages, or an object with a `messages` array) may carry `image_url`
   * and `input_audio` parts, they are taken as media and removed from the state.
   * For a `system_one` model the state may also be a list of content parts
   * (`{ type: 'text', text }`, `{ type: 'image_url', image_url: { url } }`):
   * the text is joined and each image stays where it is.
   * `lfm3-d1` and `lfm3-d1-omni` also take `video_url` parts, and see the
   * frames of the video without its soundtrack (macOS only, not supported on
   * Linux and Windows yet).
   * `lfm2-d1`, `lfm2-d1-omni`, `lfm3-d1`, `lfm3-d1-omni` and `vllm-d3` take
   * `null`, to ask about the media only. For `openbmb-minicpm-ocr-jev` the
   * state is the OCR text and `files` must be exactly 2 images.
   */
  state: DecisionContent | null
  questions: Q
  /**
   * Images, or audio clips for a model with `audioInput`, as file paths or
   * data URLs. Needs `initMultimodal()`. All media go before the state, these
   * first. `lfm2-d1-omni` takes images or one audio clip, not both.
   */
  files?: string[]
  /** Alias of `files` */
  images?: string[]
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

export type BackendDeviceInfo = {
  backend: string
  type: string
  deviceName: string
  maxMemorySize: number
  metadata?: Record<string, any>
}

export type BenchResult = {
  /** Maximum KV cache size */
  nKvMax: number
  /** Batch size */
  nBatch: number
  /** Micro-batch size */
  nUBatch: number
  /** Flash attention type (0=disabled, 1=enabled, 2=auto) */
  flashAttn: number
  /** Whether prompt processing is shared */
  isPpShared: boolean
  /** Number of GPU layers */
  nGpuLayers: number
  /** Number of threads */
  nThreads: number
  /** Number of threads for batch processing */
  nThreadsBatch: number
  /** Prompt processing tokens count */
  pp: number
  /** Text generation tokens count */
  tg: number
  /** Parallel level */
  pl: number
  /** KV cache used */
  nKv: number
  /** Time for prompt processing (ms) */
  tPp: number
  /** Speed of prompt processing (tokens/sec) */
  speedPp: number
  /** Time for text generation (ms) */
  tTg: number
  /** Speed of text generation (tokens/sec) */
  speedTg: number
  /** Total time (ms) */
  t: number
  /** Overall speed (tokens/sec) */
  speed: number
}

export type ModelInfo = {
  desc: string
  nEmbd: number
  nParams: number
  size: number
  is_recurrent: boolean
  is_hybrid: boolean
  chatTemplates: {
    llamaChat: boolean
    jinja: {
      default: boolean
      defaultCaps: {
        tools: boolean
        toolCalls: boolean
        systemRole: boolean
        parallelToolCalls: boolean
      }
      toolUse: boolean
      toolUseCaps?: {
        tools: boolean
        toolCalls: boolean
        systemRole: boolean
        parallelToolCalls: boolean
      }
    }
  }
  metadata: Record<string, string>
  isChatTemplateSupported: boolean
  /**
   * Set if the model is a typed decision model, see `LlamaContext.decide()`
   */
  decision?: DecisionModelInfo
}

export type GGUFModelInfo = {
  version?: number
  alignment?: number
  data_offset?: number
  [key: string]: string | number | undefined
}

export type FormattedChatResult = {
  type: 'jinja' | 'llama-chat'
  prompt: string
  has_media: boolean
  media_paths?: Array<string>
}

export type JinjaFormattedChatResult = {
  prompt: string
  chat_format: number
  grammar: string
  grammar_lazy: boolean
  /** Whether `grammar` is set; pass it on to completion() along with it */
  grammar_from_chat_template: boolean
  grammar_triggers: Array<{
    type: number
    value: string
    token: number
  }>
  generation_prompt?: string
  thinking_forced_open?: boolean
  thinking_start_tag?: string
  thinking_end_tag?: string
  preserved_tokens: string[]
  additional_stops: string[]
  /** Serialized PEG parser for chat output parsing (required for PEG format types) */
  chat_parser: string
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

export interface LlamaContext {
  new (
    options: LlamaModelOptions,
    onProgress?: (progress: number) => void,
  ): LlamaContext
  getSystemInfo(): string
  getModelInfo(): ModelInfo
  getUsedDevices(): string[]
  getFormattedChat(
    messages: ChatMessage[],
    chat_template?: string,
    params?: {
      jinja?: boolean
      response_format?: CompletionResponseFormat
      tools?: Tool[]
      parallel_tool_calls?: boolean
      tool_choice?: string
      enable_thinking?: boolean
      reasoning_format?: 'none' | 'auto' | 'deepseek'
      add_generation_prompt?: boolean
      now?: string | number
      chat_template_kwargs?: Record<string, string>
      force_pure_content?: boolean
    },
  ): JinjaFormattedChatResult | string
  completion(
    options: LlamaCompletionOptions,
    callback?: (token: LlamaCompletionToken) => void,
  ): Promise<LlamaCompletionResult>
  stopCompletion(): void
  tokenize(text: string, media_paths?: string[]): Promise<TokenizeResult>
  detokenize(tokens: number[]): Promise<string>
  embedding(
    text: string,
    params?: { embd_normalize?: number },
  ): Promise<EmbeddingResult>
  rerank(
    query: string,
    documents: string[],
    params?: RerankParams,
  ): Promise<RerankResult[]>
  /**
   * Answer typed questions about a state with a decision model
   * (TypeSafe `/v1/systemone` request and response)
   */
  decide(request: DecisionRequest): Promise<DecisionResult>
  saveSession(path: string): Promise<void>
  loadSession(path: string): Promise<void>
  release(): Promise<void>
  applyLoraAdapters(adapters: { path: string; scaled: number }[]): void
  removeLoraAdapters(): void
  getLoadedLoraAdapters(): { path: string; scaled: number }[]
  /**
   * Initialize multimodal support with a mmproj file
   * @param options Object containing path and optional use_gpu flag
   * @param options.path Path to the multimodal projector model file (mmproj)
   * @param options.use_gpu Whether to use GPU for multimodal processing (default: true)
   * @param options.image_min_tokens Minimum number of tokens for image input (for dynamic resolution models)
   * @param options.image_max_tokens Maximum number of tokens for image input (for dynamic resolution models).
   *                                  Lower values reduce memory usage and improve speed for high-resolution images.
   *                                  Recommended: 256-512 for faster inference, up to 4096 for maximum detail.
   * @returns boolean indicating if initialization was successful
   */
  initMultimodal(options: {
    path: string
    use_gpu?: boolean
    image_min_tokens?: number
    image_max_tokens?: number
  }): boolean

  /**
   * Check if multimodal support is enabled
   * @returns boolean indicating if multimodal is enabled
   */
  isMultimodalEnabled(): boolean

  /**
   * Get multimodal support capabilities
   * @returns Object with vision and audio support
   */
  getMultimodalSupport(): {
    vision: boolean
    audio: boolean
  }

  /**
   * How this context transcribes speech; throws without an audio projector
   */
  getASRCapabilities(): ASRCapabilities

  /**
   * Get the chat turn of the model's transcription prompt
   * @param audio Audio file path or `data:` URI, only read when the prompt depends on its length
   * @param params Language code, and context or instruction for the model
   */
  getASRPrompt(
    audio: string,
    params?: { language?: string; prompt?: string },
  ): NativeASRPrompt

  /**
   * Release multimodal support
   */
  releaseMultimodal(): void

  /**
   * Load a vocoder / codec model (codec.cpp GGUF)
   * @param options Object containing path, optional n_batch, use_gpu and kv_overrides
   * @returns true when loaded (throws otherwise)
   */
  initVocoder(options: {
    path: string
    n_batch?: number
    use_gpu?: boolean
    kv_overrides?: string[]
  }): boolean

  /**
   * Unload the vocoder model
   */
  releaseVocoder(): void

  /**
   * Check if the vocoder model is enabled
   * @returns boolean indicating if the vocoder model is enabled
   */
  isVocoderEnabled(): boolean

  /**
   * Get the TTS capabilities snapshot for the loaded backbone + vocoder
   */
  getTTSCapabilities(): NativeTTSCapabilities

  /**
   * Get the output sample rate of the loaded codec
   */
  getAudioSampleRate(): number

  /**
   * Arm a TTS request and get the completion params its format needs
   * @param speaker Speaker JSON string (`{"codec_voice": name}`) or empty for the default voice
   * @param text Text to speak
   * @param speakerId Native speaker registry id, -1 = none
   * @param instruct How to speak, for models with `canTakeInstruct`
   */
  getFormattedAudioCompletion(
    speaker: string | null,
    text: string,
    speakerId?: number,
    instruct?: string,
  ): {
    prompt: string
    grammar?: string
    embedding: boolean
    flow: 'tokens' | 'continuous_embd' | ''
    completionParams: TTSCompletionParams
  }

  /**
   * Clone a voice from raw reference PCM
   */
  createSpeaker(options: {
    pcm: Float32Array | number[]
    sample_rate: number
    ref_text?: string
    emotion?: number
  }): { id: number; family: string }

  /**
   * Remove a speaker from the native registry
   */
  releaseSpeaker(id: number): void

  /**
   * Load a speaker from a speaker file into the native registry
   */
  loadSpeaker(path: string, name?: string): { id: number; family: string }

  /**
   * Write a registry speaker to a speaker file
   */
  saveSpeaker(id: number, path: string, name?: string): void

  /**
   * List the speakers stored in a speaker file
   */
  listSpeakers(path: string): TTSSpeakerInfo[]

  /**
   * Decode audio tokens (a TTS completion's `audio_tokens`) to PCM
   */
  decodeAudioTokens(tokens: number[] | Int32Array): Promise<Float32Array>

  /**
   * Decode audio latents (a TTS completion's `audio_latents`) to PCM
   */
  decodeAudioLatents(latents: number[] | Float32Array): Promise<Float32Array>

  // Parallel decoding methods

  /**
   * Enable parallel decoding mode
   * @param params Configuration for parallel mode
   * @returns boolean indicating if successful
   */
  enableParallelMode(params: { n_parallel?: number; n_batch?: number }): boolean

  /**
   * Disable parallel decoding mode
   */
  disableParallelMode(): void

  /**
   * Queue a completion request for parallel processing
   * @param options Completion options with parallel-specific state management
   * @param callback Optional callback that receives tokens during generation and final result
   * @returns Object with requestId
   */
  queueCompletion(
    options: LlamaParallelCompletionOptions,
    callback?: (error: any, result: LlamaParallelCompletionResult) => void,
  ): { requestId: number }

  /**
   * Queue an embedding request for parallel processing
   * @param text Text to embed
   * @param params Optional embedding parameters
   * @param callback Optional result callback
   * @returns Object with requestId
   */
  queueEmbedding(
    text: string,
    params?: { embd_normalize?: number },
    callback?: (error: any, result: any) => void,
  ): { requestId: number }

  /**
   * Queue a rerank request for parallel processing
   * @param query Query text
   * @param documents Documents to rank
   * @param params Optional rerank parameters
   * @param callback Optional result callback
   * @returns Object with requestId
   */
  queueRerank(
    query: string,
    documents: string[],
    params?: RerankParams,
    callback?: (error: any, result: any) => void,
  ): { requestId: number }

  /**
   * Queue a decision request for parallel processing
   * @param request The state and the typed questions
   * @param callback Optional result callback, called with an error if the
   *                 request fails after it was queued or is cancelled
   * @returns Object with requestId
   */
  queueDecide(
    request: DecisionRequest,
    callback?: (error: Error | null, result?: DecisionResult) => void,
  ): { requestId: number }

  /**
   * Cancel a queued request
   * @param requestId Request ID to cancel
   */
  cancelRequest(requestId: number): void

  /**
   * Get current parallel processing status (one-time snapshot)
   * @returns Current parallel status
   */
  getParallelStatus(): ParallelStatus

  /**
   * Subscribe to parallel processing status changes
   * @param callback Called whenever parallel status changes
   * @returns Subscriber ID that can be used to unsubscribe
   */
  subscribeParallelStatus(
    callback: (status: ParallelStatus) => void,
  ): { subscriberId: number }

  /**
   * Unsubscribe from parallel processing status changes
   * @param subscriberId Subscriber ID returned from subscribeParallelStatus
   */
  unsubscribeParallelStatus(subscriberId: number): void

  /**
   * Clear the KV and recurrent caches.
   * This is faster than recreating the context and useful for preventing
   * cache contamination between chat sessions.
   * @param clearData If true, also clears the cache data (default: false)
   */
  clearCache(clearData?: boolean): void

  /**
   * Run a benchmark to measure model performance
   * @param pp Number of tokens to process for prompt processing benchmark
   * @param tg Number of tokens to generate for text generation benchmark
   * @param pl Parallel level (number of sequences)
   * @param nr Number of repetitions
   * @returns Benchmark results
   */
  bench(pp: number, tg: number, pl: number, nr: number): Promise<BenchResult>

  /**
   * Release the context synchronously. Intended for process exit handlers,
   * where release() cannot be awaited.
   */
  releaseSync(): void

  // static
  loadModelInfo(path: string, skip: string[]): Promise<GGUFModelInfo>
  /**
   * Release every live context synchronously.
   */
  releaseAllSync(): void
  toggleNativeLog(
    enable: boolean,
    callback: (level: string, text: string) => void,
  ): void
  /**
   * Get information about available backend devices
   * @returns Array of backend device information
   */
  getBackendDevicesInfo(): BackendDeviceInfo[]
}

export interface Module {
  LlamaContext: LlamaContext
}

export type LibVariant = 'default' | 'vulkan' | 'cuda' | 'snapdragon'

const getPlatformPackageName = (variant?: LibVariant): string => {
  const platform = process.platform
  const arch = process.arch
  const variantSuffix = variant && variant !== 'default' ? `-${variant}` : ''
  return `@fugood/node-llama-${platform}-${arch}${variantSuffix}`
}

const loadPlatformPackage = async (
  packageName: string,
): Promise<Module | null> => {
  try {
    return (await import(packageName)) as Module
  } catch (error) {
    return null
  }
}

export const loadModule = async (variant?: LibVariant): Promise<Module> => {
  const packageName = getPlatformPackageName(variant)

  // Set ADSP_LIBRARY_PATH for load HTP libs
  if (variant === 'snapdragon') {
    const adspLibraryPath = process.env.ADSP_LIBRARY_PATH
    if (!adspLibraryPath) {
      try {
        process.env.ADSP_LIBRARY_PATH = path.dirname(
          require.resolve(packageName),
        )
      } catch {
        /* no-op */
      }
    }
    const nDev = process.env.GGML_HEXAGON_NDEV
    if (!nDev) process.env.GGML_HEXAGON_NDEV = '16'
  }

  let module = await loadPlatformPackage(packageName)
  if (module) {
    return module
  }

  module = await loadPlatformPackage(getPlatformPackageName())
  if (module) {
    console.warn(
      `Not found package for variant "${variant}", fallback to default`,
    )
    return module
  }

  console.warn(`Not found package for your platform, fallback to local build`)
  // @ts-ignore
  return (await import('../build/Release/index.node')) as Module
}

export const isLibVariantAvailable = async (
  variant?: LibVariant,
): Promise<boolean> => {
  if (variant && variant !== 'default') {
    const module = await loadPlatformPackage(getPlatformPackageName(variant))
    return module != null
  }

  const defaultModule = await loadPlatformPackage(getPlatformPackageName())
  if (defaultModule) return true

  try {
    // @ts-ignore
    await import('../build/Release/index.node')
    return true
  } catch (error) {
    return false
  }
}
