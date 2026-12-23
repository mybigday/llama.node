#include "LlamaContext.h"
#include "DisposeWorker.h"
#include "EmbeddingWorker.h"
#include "RerankWorker.h"
#include "DecideWorker.h"
#include "LlamaCompletionWorker.h"
#include "LoadSessionWorker.h"
#include "SaveSessionWorker.h"
#include "TokenizeWorker.h"
#include "DetokenizeWorker.h"
#include "DecodeAudioTokenWorker.h"

#include <chrono>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>

// live contexts, so that everything can be released synchronously on process exit
static std::mutex g_contexts_mutex;
static std::set<LlamaContext *> g_contexts;
#include "ggml.h"
#include "gguf.h"
#include "chat.h"
#include "json-schema-to-grammar.h"
#include <nlohmann/json.hpp>
#include "llama-impl.h"

#include <atomic>
#include <list>
#include <mutex>
#include <queue>

using namespace rnllama;

// Helper function for formatted strings (for console logs)
template <typename... Args>
static std::string format_string(const std::string &format, Args... args) {
  int size_s = std::snprintf(nullptr, 0, format.c_str(), args...) +
               1; // +1 for null terminator
  if (size_s <= 0) {
    return "Error formatting string";
  }
  auto size = static_cast<size_t>(size_s);
  std::unique_ptr<char[]> buf(new char[size]);
  std::snprintf(buf.get(), size, format.c_str(), args...);
  return std::string(buf.get(),
                     buf.get() + size - 1); // -1 to exclude null terminator
}

using json = nlohmann::ordered_json;

static void append_chat_template_grammar_trigger(
    llama_context *ctx, common_params_sampling &sampling,
    const common_grammar_trigger &trigger) {
  if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
    auto ids = common_tokenize(ctx, trigger.value, /* add_special= */ false,
                               /* parse_special= */ true);
    if (ids.size() == 1 &&
        sampling.preserved_tokens.find(ids[0]) !=
            sampling.preserved_tokens.end()) {
      common_grammar_trigger token_trigger;
      token_trigger.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
      token_trigger.value = trigger.value;
      token_trigger.token = ids[0];
      sampling.grammar_triggers.push_back(std::move(token_trigger));
      return;
    }
  }

  sampling.grammar_triggers.push_back(trigger);
}

// loadModelInfo(path: string, skip?: string[]): object
Napi::Value LlamaContext::ModelInfo(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  std::string path = info[0].ToString().Utf8Value();

  // Convert Napi::Array to vector<string>
  std::vector<std::string> skip;
  if (info.Length() > 1 && info[1].IsArray()) {
    Napi::Array skipArray = info[1].As<Napi::Array>();
    for (uint32_t i = 0; i < skipArray.Length(); i++) {
      skip.push_back(skipArray.Get(i).ToString().Utf8Value());
    }
  }

  // `skip` goes to the reader so the (large) text of skipped arrays is never
  // built; their element counts come back in `arr_lengths` instead.
  rnllama::gguf_file_info gguf;
  if (!rnllama::read_gguf_file_info(path, gguf, skip)) {
    Napi::Error::New(env, "Failed to load model info").ThrowAsJavaScriptException();
    return env.Undefined();
  }

  auto is_skipped = [&](const char *key) {
    return std::find(skip.begin(), skip.end(), key) != skip.end();
  };

  Napi::Object metadata = Napi::Object::New(env);
  if (!is_skipped("version")) {
    metadata.Set("version", Napi::Number::New(env, gguf.version));
  }
  if (!is_skipped("alignment")) {
    metadata.Set("alignment", Napi::Number::New(env, gguf.alignment));
  }
  if (!is_skipped("data_offset")) {
    metadata.Set("data_offset", Napi::Number::New(env, gguf.data_offset));
  }

  for (const auto &[key, value] : gguf.kv) {
    metadata.Set(key, Napi::String::New(env, value));
  }

  // A skipped array key is reported by its length (e.g.
  // `tokenizer.ggml.tokens.length`), so callers can still tell vocab size.
  for (const auto &[key, length] : gguf.arr_lengths) {
    metadata.Set(key + ".length", Napi::Number::New(env, length));
  }

  return metadata;
}

// getBackendDevicesInfo(): string
Napi::Value LlamaContext::GetBackendDevicesInfo(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  std::string devices_json = rnllama::get_backend_devices_info().dump();
  return Napi::String::New(env, devices_json);
}

// node-addon-api 8.2.1 translates Napi::Error at callback return.
[[noreturn]] static void rethrowAsNapiError(Napi::Env env) {
  try {
    throw;
  } catch (const Napi::Error &) {
    throw;
  } catch (const std::exception &error) {
    throw Napi::Error::New(env, error.what());
  } catch (...) {
    throw Napi::Error::New(env, "Unknown native exception");
  }
}

template <auto method>
auto LlamaContext::CallInstance(const Napi::CallbackInfo &info) try {
  return (this->*method)(info);
} catch (...) {
  rethrowAsNapiError(info.Env());
}

template <auto method>
auto LlamaContext::CallStatic(const Napi::CallbackInfo &info) try {
  return method(info);
} catch (...) {
  rethrowAsNapiError(info.Env());
}

template <auto method>
Napi::Value LlamaContext::CallPromise(const Napi::CallbackInfo &info) {
  auto env = info.Env();
  try {
    auto result = CallInstance<method>(info);
    if (env.IsExceptionPending()) throw env.GetAndClearPendingException();
    return result;
  } catch (const Napi::Error &error) {
    auto deferred = Napi::Promise::Deferred::New(env);
    deferred.Reject(error.Value());
    return deferred.Promise();
  }
}

template <auto method>
LlamaContext::PropertyDescriptor LlamaContext::PromiseMethod(const char *name) {
  return InstanceMethod<&LlamaContext::CallPromise<method>>(name, napi_enumerable);
}

template <auto method>
LlamaContext::PropertyDescriptor LlamaContext::Method(const char *name) {
  if constexpr (std::is_member_function_pointer_v<decltype(method)>) {
    return InstanceMethod<&LlamaContext::CallInstance<method>>(name, napi_enumerable);
  } else {
    return StaticMethod<&LlamaContext::CallStatic<method>>(name, napi_enumerable);
  }
}

void LlamaContext::Init(Napi::Env env, Napi::Object &exports) try {
  Napi::Function func = DefineClass(
      env, "LlamaContext",
      {Method<&LlamaContext::GetSystemInfo>("getSystemInfo"),
       Method<&LlamaContext::GetModelInfo>("getModelInfo"),
       Method<&LlamaContext::GetUsedDevices>("getUsedDevices"),
       Method<&LlamaContext::GetFormattedChat>("getFormattedChat"),
       PromiseMethod<&LlamaContext::Completion>("completion"),
       Method<&LlamaContext::StopCompletion>("stopCompletion"),
       PromiseMethod<&LlamaContext::Tokenize>("tokenize"),
       PromiseMethod<&LlamaContext::Detokenize>("detokenize"),
       PromiseMethod<&LlamaContext::Embedding>("embedding"),
       PromiseMethod<&LlamaContext::Rerank>("rerank"),
       PromiseMethod<&LlamaContext::Decide>("decide"),
       PromiseMethod<&LlamaContext::SaveSession>("saveSession"),
       PromiseMethod<&LlamaContext::LoadSession>("loadSession"),
       Method<&LlamaContext::ApplyLoraAdapters>("applyLoraAdapters"),
       Method<&LlamaContext::RemoveLoraAdapters>("removeLoraAdapters"),
       Method<&LlamaContext::GetLoadedLoraAdapters>("getLoadedLoraAdapters"),
       Method<&LlamaContext::InitMultimodal>("initMultimodal"),
       Method<&LlamaContext::IsMultimodalEnabled>("isMultimodalEnabled"),
       Method<&LlamaContext::ReleaseMultimodal>("releaseMultimodal"),
       PromiseMethod<&LlamaContext::Release>("release"),
       Method<&LlamaContext::ReleaseSync>("releaseSync"),
       Method<&LlamaContext::ReleaseAllSync>("releaseAllSync"),
       Method<&LlamaContext::ModelInfo>("loadModelInfo"),
       Method<&LlamaContext::ToggleNativeLog>("toggleNativeLog"),
       Method<&LlamaContext::GetBackendDevicesInfo>("getBackendDevicesInfo"),
       Method<&LlamaContext::GetMultimodalSupport>("getMultimodalSupport"),
       Method<&LlamaContext::GetASRCapabilities>("getASRCapabilities"),
       Method<&LlamaContext::GetASRPrompt>("getASRPrompt"),
       Method<&LlamaContext::InitVocoder>("initVocoder"),
       Method<&LlamaContext::ReleaseVocoder>("releaseVocoder"),
       Method<&LlamaContext::IsVocoderEnabled>("isVocoderEnabled"),
       Method<&LlamaContext::GetFormattedAudioCompletion>("getFormattedAudioCompletion"),
       Method<&LlamaContext::GetTTSCapabilities>("getTTSCapabilities"),
       Method<&LlamaContext::GetAudioSampleRate>("getAudioSampleRate"),
       Method<&LlamaContext::CreateSpeaker>("createSpeaker"),
       Method<&LlamaContext::LoadSpeaker>("loadSpeaker"),
       Method<&LlamaContext::SaveSpeaker>("saveSpeaker"),
       Method<&LlamaContext::ListSpeakers>("listSpeakers"),
       Method<&LlamaContext::ReleaseSpeaker>("releaseSpeaker"),
       PromiseMethod<&LlamaContext::DecodeAudioTokens>("decodeAudioTokens"),
       PromiseMethod<&LlamaContext::DecodeAudioLatents>("decodeAudioLatents"),
       // Parallel decoding methods
       Method<&LlamaContext::EnableParallelMode>("enableParallelMode"),
       Method<&LlamaContext::DisableParallelMode>("disableParallelMode"),
       Method<&LlamaContext::QueueCompletion>("queueCompletion"),
       Method<&LlamaContext::QueueEmbedding>("queueEmbedding"),
       Method<&LlamaContext::QueueRerank>("queueRerank"),
       Method<&LlamaContext::QueueDecide>("queueDecide"),
       Method<&LlamaContext::CancelRequest>("cancelRequest"),
       Method<&LlamaContext::GetParallelStatus>("getParallelStatus"),
       Method<&LlamaContext::SubscribeParallelStatus>("subscribeParallelStatus"),
       Method<&LlamaContext::UnsubscribeParallelStatus>("unsubscribeParallelStatus"),
       Method<&LlamaContext::ClearCache>("clearCache"),
       Method<&LlamaContext::Bench>("bench")});
  Napi::FunctionReference *constructor = new Napi::FunctionReference();
  *constructor = Napi::Persistent(func);
#if NAPI_VERSION > 5
  env.SetInstanceData(constructor);
#endif
  exports.Set("LlamaContext", func);
} catch (...) {
  rethrowAsNapiError(env);
}

static int32_t pooling_type_from_str(const std::string &s) {
  if (s == "none")
    return LLAMA_POOLING_TYPE_NONE;
  if (s == "mean")
    return LLAMA_POOLING_TYPE_MEAN;
  if (s == "cls")
    return LLAMA_POOLING_TYPE_CLS;
  if (s == "last")
    return LLAMA_POOLING_TYPE_LAST;
  if (s == "rank")
    return LLAMA_POOLING_TYPE_RANK;
  return LLAMA_POOLING_TYPE_UNSPECIFIED;
}

// construct({ model, embedding, n_ctx, n_batch, n_threads, n_gpu_layers,
// use_mlock, use_mmap }, onProgress?: (progress: number) => void): LlamaContext throws error
LlamaContext::LlamaContext(const Napi::CallbackInfo &info) try
    : Napi::ObjectWrap<LlamaContext>(info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Object expected").ThrowAsJavaScriptException();
  }
  auto options = info[0].As<Napi::Object>();

  common_params params;
  params.fit_params = false;

  params.model.path = get_option<std::string>(options, "model", "");
  if (params.model.path.empty()) {
    Napi::TypeError::New(env, "Model is required").ThrowAsJavaScriptException();
  }

  params.vocab_only = get_option<bool>(options, "vocab_only", false);
  if (params.vocab_only) {
    params.warmup = false;
  }

  params.chat_template = get_option<std::string>(options, "chat_template", "");

  params.n_ctx = get_option<int32_t>(options, "n_ctx", 512);
  params.n_batch = get_option<int32_t>(options, "n_batch", 2048);
  params.n_ubatch = get_option<int32_t>(options, "n_ubatch", 512);
  params.n_parallel = get_option<int32_t>(options, "n_parallel", 1); // Default to 1 for compatibility
  params.embedding = get_option<bool>(options, "embedding", false);
  if (params.embedding) {
    // For non-causal models, batch size must be equal to ubatch size
    params.n_ubatch = params.n_batch;
  }
  params.embd_normalize = get_option<int32_t>(options, "embd_normalize", 2);
  params.pooling_type = (enum llama_pooling_type)pooling_type_from_str(
      get_option<std::string>(options, "pooling_type", "").c_str());

  params.cpuparams.n_threads =
      get_option<int32_t>(options, "n_threads", common_cpu_get_num_math() / 2);
  params.n_gpu_layers = get_option<int32_t>(options, "n_gpu_layers", -1);

  auto flash_attn_type = get_option<std::string>(options, "flash_attn_type", "auto");
  if (!flash_attn_type.empty()) {
    params.flash_attn_type = (enum llama_flash_attn_type)flash_attn_type_from_str(flash_attn_type.c_str());
  } else {
    params.flash_attn_type = get_option<bool>(options, "flash_attn", false) ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
  }

  params.cache_type_k = kv_cache_type_from_str(
      get_option<std::string>(options, "cache_type_k", "f16"));
  params.cache_type_v = kv_cache_type_from_str(
      get_option<std::string>(options, "cache_type_v", "f16"));
  params.ctx_shift = get_option<bool>(options, "ctx_shift", true);
  params.kv_unified = get_option<bool>(options, "kv_unified", false);
  params.swa_full = get_option<bool>(options, "swa_full", false);

  params.rope_freq_base = get_option<float>(options, "rope_freq_base", 0.0f);
  params.rope_freq_scale = get_option<float>(options, "rope_freq_scale", 0.0f);

  // Keep LLAMA_LOAD_MODE_AUTO (mmap unless a device cannot use it) unless
  // use_mmap is given or use_mlock is set
  const bool has_use_mmap =
      options.Has("use_mmap") && !is_nil(options.Get("use_mmap"));
  const bool use_mlock = get_option<bool>(options, "use_mlock", false);
  if (has_use_mmap || use_mlock) {
    const bool use_mmap = get_option<bool>(options, "use_mmap", true);
    params.load_mode = use_mmap
                           ? (use_mlock ? LLAMA_LOAD_MODE_MMAP_MLOCK
                                        : LLAMA_LOAD_MODE_MMAP)
                           : (use_mlock ? LLAMA_LOAD_MODE_MLOCK
                                        : LLAMA_LOAD_MODE_NONE);
  }
  // Lazy tensors need mmap; llama.cpp falls back to a full read without it
  const auto lazy_mode = get_option<std::string>(options, "lazy_mode", "auto");
  params.lazy_mode = lazy_mode == "on"    ? LLAMA_LAZY_MODE_ON
                     : lazy_mode == "off" ? LLAMA_LAZY_MODE_OFF
                                          : LLAMA_LAZY_MODE_AUTO;
  params.no_extra_bufts = get_option<bool>(options, "no_extra_bufts", false);
  params.numa =
      static_cast<ggml_numa_strategy>(get_option<uint32_t>(options, "numa", 0));

  int n_cpu_moe = get_option<int32_t>(options, "n_cpu_moe", 0);
  if (n_cpu_moe > 0) {
    static std::list<std::string> buft_overrides;
    for (int i = 0; i < n_cpu_moe; ++i) {
      buft_overrides.push_back(string_format("blk\\.%d\\.ffn_(up|down|gate)_exps", i));
      params.tensor_buft_overrides.push_back({buft_overrides.back().c_str(), ggml_backend_cpu_buffer_type()});
    }
    params.tensor_buft_overrides.push_back({nullptr, nullptr});
  }

  auto cpu_mask = get_option<std::string>(options, "cpu_mask", "");
  if (!cpu_mask.empty()) {
    params.cpuparams.mask_valid = true;
    if (!parse_cpu_mask(cpu_mask, params.cpuparams.cpumask)) {
      Napi::TypeError::New(env, "Invalid cpu_mask").ThrowAsJavaScriptException();
    }
  }

  params.cpuparams.strict_cpu = get_option<bool>(options, "cpu_strict", false);
  params.cpuparams_batch = params.cpuparams;

  try {
    apply_speculative_options(options, params);
  } catch (const std::exception &e) {
    Napi::TypeError::New(env, e.what()).ThrowAsJavaScriptException();
    return;
  }

  llama_backend_init();
  llama_numa_init(params.numa);

  // Parse devices array
  if (options.Has("devices") && options.Get("devices").IsArray()) {
    std::vector<ggml_backend_dev_t> devs;
    auto devices_array = options.Get("devices").As<Napi::Array>();
    for (size_t i = 0; i < devices_array.Length(); i++) {
      auto device_name = devices_array.Get(i).ToString().Utf8Value();
      auto * dev = ggml_backend_dev_by_name(device_name.c_str());
      if (dev) {
        devs.push_back(dev);
      }
      // Skip invalid device names silently
    }
    if (!devs.empty()) {
      params.devices = devs;
      params.devices.push_back(nullptr); // nullptr terminator required by llama.cpp
    }
  }

  // Parse split_mode: how to split the model across multiple GPUs
  // (same as the llama.cpp `--split-mode` argument)
  {
    auto split_mode = get_option<std::string>(options, "split_mode", "");
    if (split_mode == "none") {
      params.split_mode = LLAMA_SPLIT_MODE_NONE;
    } else if (split_mode == "layer") {
      params.split_mode = LLAMA_SPLIT_MODE_LAYER;
    } else if (split_mode == "row") {
      params.split_mode = LLAMA_SPLIT_MODE_ROW;
    } else if (split_mode == "tensor") {
      params.split_mode = LLAMA_SPLIT_MODE_TENSOR;
    } else if (!split_mode.empty()) {
      Napi::TypeError::New(env, "split_mode must be one of: none, layer, row, tensor")
          .ThrowAsJavaScriptException();
      return;
    }
  }

  // The GPU used for the whole model when split_mode is "none", and for
  // scratch/small tensors otherwise (same as the llama.cpp `--main-gpu` argument)
  params.main_gpu = get_option<int32_t>(options, "main_gpu", params.main_gpu);

  // Parse tensor_split: array of proportions or a comma-separated string
  // (same format as the llama.cpp `--tensor-split` argument, e.g. "3,1")
  if (options.Has("tensor_split") && !is_nil(options.Get("tensor_split"))) {
    std::vector<float> split;
    auto value = options.Get("tensor_split");
    if (value.IsArray()) {
      auto array = value.As<Napi::Array>();
      for (uint32_t i = 0; i < array.Length(); i++) {
        split.push_back(array.Get(i).ToNumber().FloatValue());
      }
    } else if (value.IsString()) {
      std::stringstream ss(value.ToString().Utf8Value());
      std::string item;
      while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
          split.push_back(std::stof(item));
        }
      }
    }
    if (split.size() > llama_max_devices()) {
      Napi::TypeError::New(env, string_format("tensor_split has %zu entries, but system only supports %zu devices",
                                              split.size(), llama_max_devices()))
          .ThrowAsJavaScriptException();
      return;
    }
    for (size_t i = 0; i < llama_max_devices(); i++) {
      params.tensor_split[i] = i < split.size() ? split[i] : 0.0f;
    }
  }

  std::vector<common_adapter_lora_info> lora;
  auto lora_path = get_option<std::string>(options, "lora", "");
  auto lora_scaled = get_option<float>(options, "lora_scaled", 1.0f);
  if (!lora_path.empty()) {
    common_adapter_lora_info la;
    la.path = lora_path;
    la.scale = lora_scaled;
    lora.push_back(la);
  }

  if (options.Has("lora_list") && options.Get("lora_list").IsArray()) {
    auto lora_list = options.Get("lora_list").As<Napi::Array>();
    for (uint32_t i = 0; i < lora_list.Length(); i++) {
      auto lora_adapter = lora_list.Get(i).As<Napi::Object>();
      if (lora_adapter.Has("path")) {
        common_adapter_lora_info la;
        la.path = lora_adapter.Get("path").ToString();
        la.scale = lora_adapter.Get("scaled").ToNumber().FloatValue();
        lora.push_back(la);
      }
    }
  }
  // Initialize validity flag for async callback safety
  _context_valid = std::make_shared<std::atomic<bool>>(true);

  // Use rn-llama context instead of direct session
  auto context = std::make_unique<llama_rn_context>();
  _rn_ctx = context.get();
  const int32_t state_cache_budget_mb =
      get_option<int32_t>(options, "state_cache_budget_mb", 160);
  _rn_ctx->state_cache_budget_bytes =
      state_cache_budget_mb > 0
          ? static_cast<size_t>(state_cache_budget_mb) * 1024 * 1024
          : 0;
  _rn_ctx->state_cache_max_checkpoints =
      get_option<int32_t>(options, "state_cache_max_checkpoints", 8);
  _rn_ctx->is_load_interrupted = false;
  _rn_ctx->loading_progress = 0;

  // Set up progress callback if provided
  if (info.Length() >= 2 && info[1].IsFunction()) {
    _progress_tsfn = Napi::ThreadSafeFunction::New(
        env, info[1].As<Napi::Function>(), "Model Loading Progress", 0, 1);
    params.load_progress_callback = [](float progress, void *user_data) {
      LlamaContext *self = static_cast<LlamaContext *>(user_data);
      unsigned int percentage = static_cast<unsigned int>(100 * progress);

      // Only call callback if progress increased
      if (percentage > self->_rn_ctx->loading_progress) {
        self->_rn_ctx->loading_progress = percentage;

        // Create a heap-allocated copy of the percentage
        auto *data = new unsigned int(percentage);

        // Queue callback to be executed on the JavaScript thread
        auto status = self->_progress_tsfn.NonBlockingCall(
            data, [](Napi::Env env, Napi::Function jsCallback, unsigned int *data) {
              jsCallback.Call({Napi::Number::New(env, *data)});
              delete data;
            });

        // If the call failed, clean up the data
        if (status != napi_ok) {
          delete data;
        }
      }

      // Return true to continue loading, false to interrupt
      return !self->_rn_ctx->is_load_interrupted;
    };
    params.load_progress_callback_user_data = this;
  }

  struct ReleaseProgress {
    Napi::ThreadSafeFunction function;
    ~ReleaseProgress() {
      if (function) function.Release();
    }
  } progress{_progress_tsfn};

  if (!_rn_ctx->loadModel(params)) {
    throw Napi::TypeError::New(env, "Failed to load model");
  }

  // Collect used devices from the loaded model
  if (_rn_ctx->llama_init->model()) {
    const auto &model_devices = _rn_ctx->llama_init->model()->devices;
    for (auto dev : model_devices) {
      const char *dev_name = ggml_backend_dev_name(dev.dev);
      if (dev_name != nullptr) {
        _used_devices.push_back(std::string(dev_name));
      }
    }
  }

  // Handle LoRA adapters through rn-llama
  if (!lora.empty()) {
    _rn_ctx->applyLoraAdapters(lora);
  }

  _info = common_params_get_system_info(params);

  {
    std::lock_guard<std::mutex> lock(g_contexts_mutex);
    g_contexts.insert(this);
  }
  context.release();
} catch (...) {
  rethrowAsNapiError(info.Env());
}

LlamaContext::~LlamaContext() {
  {
    std::lock_guard<std::mutex> lock(g_contexts_mutex);
    g_contexts.erase(this);
  }

  // Invalidate the context to prevent use-after-free in async callbacks
  if (_context_valid) {
    _context_valid->store(false);
  }

  // Interrupt model loading if in progress
  if (_rn_ctx) {
    _rn_ctx->is_load_interrupted = true;
  }

  // The DisposeWorker is responsible for cleanup of _rn_ctx
  // If _rn_ctx is still not null here, it means disposal was not properly initiated
  if (_rn_ctx) {
    try {
      delete _rn_ctx;
      _rn_ctx = nullptr;
    } catch (...) {
      // Ignore errors during cleanup to avoid crashes in destructor
    }
  }
}

// getSystemInfo(): string
Napi::Value LlamaContext::GetSystemInfo(const Napi::CallbackInfo &info) {
  return Napi::String::New(info.Env(), _info);
}


// Store log messages for processing
struct LogMessage {
  std::string level;
  std::string text;
};

// Global variables for logging
static Napi::ThreadSafeFunction g_tsfn;
static std::atomic<bool> g_logging_enabled{false};
static std::mutex g_mutex;
static std::queue<LogMessage> g_message_queue;

// Forward declaration of the cleanup function
extern "C" void cleanup_logging();

// toggleNativeLog(enable: boolean, callback: (log: string) => void): void
void LlamaContext::ToggleNativeLog(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  bool enable = info[0].ToBoolean().Value();

  if (enable) {
    if (!info[1].IsFunction()) {
      Napi::TypeError::New(env, "Callback function required")
          .ThrowAsJavaScriptException();
      return;
    }

    // First clean up existing thread-safe function if any
    if (g_logging_enabled) {
      g_tsfn.Release();
      g_logging_enabled = false;
    }

    // Create thread-safe function that can be called from any thread
    g_tsfn = Napi::ThreadSafeFunction::New(env, info[1].As<Napi::Function>(),
                                           "LLAMA Logger", 0, 1, [](Napi::Env) {
                                             // Finalizer callback - nothing
                                             // needed here
                                           });

    g_logging_enabled = true;

    // Set up log callback
    llama_log_set(
        [](ggml_log_level level, const char *text, void *user_data) {
          // First call the default logger
          llama_log_callback_default(level, text, user_data);

          if (!g_logging_enabled)
            return;

          // Determine log level string
          std::string level_str = "";
          if (level == GGML_LOG_LEVEL_ERROR) {
            level_str = "error";
          } else if (level == GGML_LOG_LEVEL_INFO) {
            level_str = "info";
          } else if (level == GGML_LOG_LEVEL_WARN) {
            level_str = "warn";
          }

          // Create a heap-allocated copy of the data
          auto *data = new LogMessage{level_str, text};

          // Queue callback to be executed on the JavaScript thread
          auto status = g_tsfn.BlockingCall(
              data,
              [](Napi::Env env, Napi::Function jsCallback, LogMessage *data) {
                // This code runs on the JavaScript thread
                jsCallback.Call({Napi::String::New(env, data->level),
                                 Napi::String::New(env, data->text)});
                delete data;
              });

          // If the call failed (e.g., runtime is shutting down), clean up the
          // data
          if (status != napi_ok) {
            delete data;
          }
        },
        nullptr);
  } else {
    // Disable logging
    if (g_logging_enabled) {
      g_logging_enabled = false;
      g_tsfn.Release();
      llama_log_set(llama_log_callback_default, nullptr);
    }
  }
}

// getModelInfo(): object
Napi::Value LlamaContext::GetModelInfo(const Napi::CallbackInfo &info) {
  if (!_rn_ctx || !_rn_ctx->model) {
    Napi::TypeError::New(info.Env(), "Model not loaded")
        .ThrowAsJavaScriptException();
  }
  char desc[1024];
  auto model = _rn_ctx->model;
  llama_model_desc(model, desc, sizeof(desc));

  int count = llama_model_meta_count(model);
  Napi::Object metadata = Napi::Object::New(info.Env());
  for (int i = 0; i < count; i++) {
    char key[256];
    llama_model_meta_key_by_index(model, i, key, sizeof(key));
    char val[16384];
    llama_model_meta_val_str_by_index(model, i, val, sizeof(val));

    metadata.Set(key, val);
  }
  Napi::Object details = Napi::Object::New(info.Env());
  details.Set("desc", desc);
  details.Set("nEmbd", llama_model_n_embd(model));
  details.Set("nParams", llama_model_n_params(model));
  details.Set("size", llama_model_size(model));
  details.Set("is_recurrent", llama_model_is_recurrent(model));
  details.Set("is_hybrid", llama_model_is_hybrid(model));

  Napi::Object chatTemplates = Napi::Object::New(info.Env());
  chatTemplates.Set("llamaChat", _rn_ctx->validateModelChatTemplate(false, nullptr));
  Napi::Object jinja = Napi::Object::New(info.Env());
  jinja.Set("default", _rn_ctx->validateModelChatTemplate(true, nullptr));
  Napi::Object defaultCaps = Napi::Object::New(info.Env());
  auto default_caps = common_chat_templates_get_caps(_rn_ctx->templates.get(), "");
  defaultCaps.Set("tools", default_caps.supports_tools);
  defaultCaps.Set("toolCalls", default_caps.supports_tool_calls);
  defaultCaps.Set("systemRole", default_caps.supports_system_role);
  defaultCaps.Set("parallelToolCalls", default_caps.supports_parallel_tool_calls);
  jinja.Set("defaultCaps", defaultCaps);
  bool hasToolUse = common_chat_templates_has_variant(_rn_ctx->templates.get(), "tool_use");
  jinja.Set("toolUse", hasToolUse);
  if (hasToolUse) {
    Napi::Object toolUseCaps = Napi::Object::New(info.Env());
    auto tool_use_caps = common_chat_templates_get_caps(_rn_ctx->templates.get(), "tool_use");
    toolUseCaps.Set("tools", tool_use_caps.supports_tools);
    toolUseCaps.Set("toolCalls", tool_use_caps.supports_tool_calls);
    toolUseCaps.Set("systemRole", tool_use_caps.supports_system_role);
    toolUseCaps.Set("parallelToolCalls", tool_use_caps.supports_parallel_tool_calls);
    jinja.Set("toolUseCaps", toolUseCaps);
  }
  chatTemplates.Set("jinja", jinja);
  details.Set("chatTemplates", chatTemplates);

  details.Set("metadata", metadata);

  // Deprecated: use chatTemplates.llamaChat instead
  details.Set("isChatTemplateSupported",
              _rn_ctx->validateModelChatTemplate(false, nullptr));
  if (_rn_ctx->decision.is_decision_model()) {
    details.Set("decision",
                json_parse(info.Env(), _rn_ctx->decision.info().dump()));
  }
  return details;
}

// getUsedDevices(): string[]
Napi::Value LlamaContext::GetUsedDevices(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  Napi::Array devices = Napi::Array::New(env, _used_devices.size());
  for (size_t i = 0; i < _used_devices.size(); i++) {
    devices[i] = Napi::String::New(env, _used_devices[i]);
  }
  return devices;
}


// getFormattedChat(
//   messages: [{ role: string, content: string }],
//   chat_template: string,
//   params: { jinja: boolean, json_schema: string, tools: string,
//   parallel_tool_calls: boolean, tool_choice: string }
// ): object | string
Napi::Value LlamaContext::GetFormattedChat(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed").ThrowAsJavaScriptException();
  }
  if (info.Length() < 1 || !info[0].IsArray()) {
    Napi::TypeError::New(env, "Array expected").ThrowAsJavaScriptException();
  }
  auto messages = json_stringify(info[0].As<Napi::Array>());
  auto chat_template = info[1].IsString() ? info[1].ToString().Utf8Value() : "";

  auto has_params = info.Length() >= 3;
  auto params =
      has_params ? info[2].As<Napi::Object>() : Napi::Object::New(env);

  if (get_option<bool>(params, "jinja", true)) {
    std::string json_schema_str = "";
    if (!is_nil(params.Get("response_format"))) {
      auto response_format = params.Get("response_format").As<Napi::Object>();
      auto response_format_type =
          get_option<std::string>(response_format, "type", "text");
      if (response_format_type == "json_schema" &&
          response_format.Has("json_schema")) {
        auto json_schema =
            response_format.Get("json_schema").As<Napi::Object>();
        json_schema_str =
            json_schema.Has("schema")
                ? json_stringify(json_schema.Get("schema").As<Napi::Object>())
                : "{}";
      } else if (response_format_type == "json_object") {
        json_schema_str =
            response_format.Has("schema")
                ? json_stringify(
                      response_format.Get("schema").As<Napi::Object>())
                : R"({"type":"object"})";
      }
    }
    auto tools_str = !is_nil(params.Get("tools"))
                         ? json_stringify(params.Get("tools").As<Napi::Array>())
                         : "";
    auto parallel_tool_calls =
        get_option<bool>(params, "parallel_tool_calls", false);
    auto tool_choice = get_option<std::string>(params, "tool_choice", "");
    auto enable_thinking = get_option<bool>(params, "enable_thinking", false);
    auto reasoning_format = get_option<std::string>(params, "reasoning_format", "none");
    auto add_generation_prompt = get_option<bool>(params, "add_generation_prompt", true);
    auto now_str = get_option<std::string>(params, "now", "");
    auto force_pure_content = get_option<bool>(params, "force_pure_content", false);

    std::map<std::string, std::string> chat_template_kwargs;
    if (params.Has("chat_template_kwargs") && params.Get("chat_template_kwargs").IsObject()) {
      auto kwargs_obj = params.Get("chat_template_kwargs").As<Napi::Object>();
      auto props = kwargs_obj.GetPropertyNames();
      for (uint32_t i = 0; i < props.Length(); i++) {
        auto key = props.Get(i).ToString().Utf8Value();
        auto val = kwargs_obj.Get(key).ToString().Utf8Value();
        chat_template_kwargs[key] = val;
      }
    }

    common_chat_params chatParams;
    try {
      chatParams = _rn_ctx->getFormattedChatWithJinja(
          messages, chat_template, json_schema_str, tools_str,
          parallel_tool_calls, tool_choice, enable_thinking, reasoning_format,
          add_generation_prompt, now_str, chat_template_kwargs, force_pure_content);
    } catch (const nlohmann::json_abi_v3_12_0::detail::parse_error& e) {
      Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
      return env.Undefined();
    } catch (const std::invalid_argument& e) {
      Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
      return env.Undefined();
    } catch (const std::runtime_error& e) {
      Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
      return env.Undefined();
    } catch (const std::exception &e) {
      Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
      return env.Undefined();
    }

    Napi::Object result = Napi::Object::New(env);
    result.Set("prompt", chatParams.prompt.str());
    // chat_format: int
    result.Set("chat_format", static_cast<int>(chatParams.format));
    // grammar: string
    result.Set("grammar", chatParams.grammar);
    // grammar_lazy: boolean
    result.Set("grammar_lazy", chatParams.grammar_lazy);
    // grammar_from_chat_template: boolean
    result.Set("grammar_from_chat_template", !chatParams.grammar.empty());
    // grammar_triggers: [{ value: string, token: number }]
    Napi::Array grammar_triggers = Napi::Array::New(env);
    for (size_t i = 0; i < chatParams.grammar_triggers.size(); i++) {
      const auto &trigger = chatParams.grammar_triggers[i];
      Napi::Object triggerObj = Napi::Object::New(env);
      triggerObj.Set("type", Napi::Number::New(env, trigger.type));
      triggerObj.Set("value", Napi::String::New(env, trigger.value));
      triggerObj.Set("token", Napi::Number::New(env, trigger.token));
      grammar_triggers.Set(i, triggerObj);
    }
    result.Set("grammar_triggers", grammar_triggers);
    result.Set("generation_prompt", chatParams.generation_prompt);
    result.Set("thinking_forced_open", is_thinking_forced_open(chatParams));
    if (!chatParams.thinking_start_tag.empty()) {
      result.Set("thinking_start_tag", chatParams.thinking_start_tag);
    }
    if (!chatParams.thinking_end_tags.empty()) {
      result.Set("thinking_end_tag", chatParams.thinking_end_tags.front());
    }
    // preserved_tokens: string[]
    Napi::Array preserved_tokens = Napi::Array::New(env);
    for (size_t i = 0; i < chatParams.preserved_tokens.size(); i++) {
      preserved_tokens.Set(
          i, Napi::String::New(env, chatParams.preserved_tokens[i].c_str()));
    }
    result.Set("preserved_tokens", preserved_tokens);
    // additional_stops: string[]
    Napi::Array additional_stops = Napi::Array::New(env);
    for (size_t i = 0; i < chatParams.additional_stops.size(); i++) {
      additional_stops.Set(
          i, Napi::String::New(env, chatParams.additional_stops[i].c_str()));
    }
    result.Set("additional_stops", additional_stops);
    // chat_parser: string (serialized PEG parser for chat output parsing)
    result.Set("chat_parser", chatParams.parser.empty() ? std::string() : chatParams.parser.save());

    return result;
  } else {
    auto formatted =
        _rn_ctx->getFormattedChat(messages, chat_template);
    return Napi::String::New(env, formatted);
  }
}

// completion(options: LlamaCompletionOptions, onToken?: (token: string) =>
// void): Promise<LlamaCompletionResult>
Napi::Value LlamaContext::Completion(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Object expected").ThrowAsJavaScriptException();
  }
  if (info.Length() >= 2 && !info[1].IsFunction()) {
    Napi::TypeError::New(env, "Function expected").ThrowAsJavaScriptException();
  }
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed")
        .ThrowAsJavaScriptException();
  }
  if (_wip != nullptr) {
    Napi::TypeError::New(env, "Another completion is in progress")
        .ThrowAsJavaScriptException();
  }
  if (_rn_ctx && !_rn_ctx->canGenerateText()) {
    Napi::Error::New(env, "This model only answers decisions, see decide()")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  auto options = info[0].As<Napi::Object>();

  std::vector<std::string> stop_words;
  if (options.Has("stop") && options.Get("stop").IsArray()) {
    auto stop_words_array = options.Get("stop").As<Napi::Array>();
    for (size_t i = 0; i < stop_words_array.Length(); i++) {
      stop_words.push_back(stop_words_array.Get(i).ToString().Utf8Value());
    }
  }

  // Process media_paths parameter
  std::vector<std::string> media_paths;
  if (options.Has("media_paths")) {
    if (options.Get("media_paths").IsArray()) {
      auto media_paths_array = options.Get("media_paths").As<Napi::Array>();
      for (size_t i = 0; i < media_paths_array.Length(); i++) {
        media_paths.push_back(media_paths_array.Get(i).ToString().Utf8Value());
      }
    } else if (options.Get("media_paths").IsString()) {
      media_paths.push_back(options.Get("media_paths").ToString().Utf8Value());
    }
  }

  // Check if multimodal is enabled when media_paths are provided
  if (!media_paths.empty() && !(_rn_ctx->has_multimodal && _rn_ctx->mtmd_wrapper != nullptr)) {
    Napi::Error::New(env, "Multimodal support must be enabled via "
                          "initMultimodal to use media_paths")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }

  int32_t chat_format = get_option<int32_t>(options, "chat_format", 0);
  std::string generation_prompt =
      get_option<std::string>(options, "generation_prompt", "");
  std::string reasoning_format = get_option<std::string>(options, "reasoning_format", "none");
  std::string chat_parser = get_option<std::string>(options, "chat_parser", "");
  common_chat_params jinja_chat_params;
  bool has_jinja_chat_params = false;

  common_params params = _rn_ctx->params;
  try {
    apply_speculative_options(options, params);
  } catch (const std::exception &e) {
    Napi::TypeError::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Undefined();
  }

  params.sampling.grammar = {};
  params.sampling.generation_prompt.clear();
  params.sampling.grammar_triggers.clear();
  params.sampling.preserved_tokens.clear();
  auto grammar_from_params = get_option<std::string>(options, "grammar", "");
  auto has_grammar_set = !grammar_from_params.empty();
  if (has_grammar_set) {
    // A grammar returned by getFormattedChat starts at the generation prompt:
    // TOOL_CALLS makes the sampler skip it. Other grammars describe the output
    // alone, and with `messages` the grammar param is always the caller's own.
    const bool from_chat_template =
        get_option<bool>(options, "grammar_from_chat_template", false) &&
        !(options.Has("messages") && options.Get("messages").IsArray());
    params.sampling.grammar = {from_chat_template
                                   ? COMMON_GRAMMAR_TYPE_TOOL_CALLS
                                   : COMMON_GRAMMAR_TYPE_USER,
                               grammar_from_params};
  }

  std::string json_schema_str = "";
  if (options.Has("response_format")) {
    auto response_format = options.Get("response_format").As<Napi::Object>();
    auto response_format_type =
        get_option<std::string>(response_format, "type", "text");
    if (response_format_type == "json_schema" &&
        response_format.Has("json_schema")) {
      auto json_schema = response_format.Get("json_schema").As<Napi::Object>();
      json_schema_str =
          json_schema.Has("schema")
              ? json_stringify(json_schema.Get("schema").As<Napi::Object>())
              : "{}";
    } else if (response_format_type == "json_object") {
      json_schema_str =
          response_format.Has("schema")
              ? json_stringify(response_format.Get("schema").As<Napi::Object>())
              : R"({"type":"object"})";
    }
  }

  // Handle preserved_tokens from options
  if (options.Has("preserved_tokens")) {
    auto preserved_tokens = options.Get("preserved_tokens").As<Napi::Array>();
    for (size_t i = 0; i < preserved_tokens.Length(); i++) {
      auto token = preserved_tokens.Get(i).ToString().Utf8Value();
      auto ids =
          common_tokenize(_rn_ctx->ctx, token, /* add_special= */ false,
                          /* parse_special= */ true);
      if (ids.size() == 1) {
        params.sampling.preserved_tokens.insert(ids[0]);
      }
    }
  }

  // Handle grammar_triggers from options
  if (options.Has("grammar_triggers")) {
    auto grammar_triggers = options.Get("grammar_triggers").As<Napi::Array>();
    for (size_t i = 0; i < grammar_triggers.Length(); i++) {
      auto trigger_obj = grammar_triggers.Get(i).As<Napi::Object>();

      auto type = static_cast<common_grammar_trigger_type>(
          trigger_obj.Get("type").ToNumber().Int32Value());
      auto word = trigger_obj.Get("value").ToString().Utf8Value();

      if (type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
        auto ids =
            common_tokenize(_rn_ctx->ctx, word, /* add_special= */ false,
                            /* parse_special= */ true);
        if (ids.size() == 1) {
          auto token = ids[0];
          if (std::find(params.sampling.preserved_tokens.begin(),
                        params.sampling.preserved_tokens.end(),
                        (llama_token)token) ==
              params.sampling.preserved_tokens.end()) {
            throw std::runtime_error(
                "Grammar trigger word should be marked as preserved token");
          }
          common_grammar_trigger trigger;
          trigger.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
          trigger.value = word;
          trigger.token = token;
          params.sampling.grammar_triggers.push_back(std::move(trigger));
        } else {
          params.sampling.grammar_triggers.push_back(
              {COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
        }
      } else {
        common_grammar_trigger trigger;
        trigger.type = type;
        trigger.value = word;
        if (type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
          auto token =
              (llama_token)trigger_obj.Get("token").ToNumber().Int32Value();
          trigger.token = token;
        }
        params.sampling.grammar_triggers.push_back(std::move(trigger));
      }
    }
  }

  // Handle grammar_lazy from options
  if (options.Has("grammar_lazy")) {
    params.sampling.grammar_lazy =
        options.Get("grammar_lazy").ToBoolean().Value();
  }

  if (options.Has("messages") && options.Get("messages").IsArray()) {
    auto messages = options.Get("messages").As<Napi::Array>();
    auto chat_template = get_option<std::string>(options, "chat_template", "");
    auto jinja = get_option<bool>(options, "jinja", true);
    if (jinja) {
      auto tools_str =
          !is_nil(options.Get("tools"))
              ? json_stringify(options.Get("tools").As<Napi::Array>())
              : "";
      auto parallel_tool_calls =
          get_option<bool>(options, "parallel_tool_calls", false);
      auto tool_choice =
          get_option<std::string>(options, "tool_choice", "none");
      auto enable_thinking = get_option<bool>(options, "enable_thinking", true);
      auto add_generation_prompt = get_option<bool>(options, "add_generation_prompt", true);
      auto now_str = get_option<std::string>(options, "now", "");
      auto force_pure_content = get_option<bool>(options, "force_pure_content", false);

      std::map<std::string, std::string> chat_template_kwargs;
      if (options.Has("chat_template_kwargs") && options.Get("chat_template_kwargs").IsObject()) {
        auto kwargs_obj = options.Get("chat_template_kwargs").As<Napi::Object>();
        auto props = kwargs_obj.GetPropertyNames();
        for (uint32_t i = 0; i < props.Length(); i++) {
          auto key = props.Get(i).ToString().Utf8Value();
          auto val = kwargs_obj.Get(key).ToString().Utf8Value();
          chat_template_kwargs[key] = val;
        }
      }

      common_chat_params chatParams;

      try {
        chatParams = _rn_ctx->getFormattedChatWithJinja(
            json_stringify(messages), chat_template,
            json_schema_str, tools_str, parallel_tool_calls, tool_choice, enable_thinking, reasoning_format,
            add_generation_prompt, now_str, chat_template_kwargs, force_pure_content);
      } catch (const std::exception &e) {
        Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
        return env.Undefined();
      }

      params.prompt = chatParams.prompt.str();
      jinja_chat_params = chatParams;
      has_jinja_chat_params = true;

      chat_format = chatParams.format;
      generation_prompt = chatParams.generation_prompt;
      chat_parser = chatParams.parser.empty() ? std::string() : chatParams.parser.save();

      for (const auto &token : chatParams.preserved_tokens) {
        auto ids =
            common_tokenize(_rn_ctx->ctx, token, /* add_special= */ false,
                            /* parse_special= */ true);
        if (ids.size() == 1) {
          params.sampling.preserved_tokens.insert(ids[0]);
        }
      }

      if (!has_grammar_set) {
        // grammar param always wins jinja template & json_schema
        auto grammar_type = !tools_str.empty()
                                ? COMMON_GRAMMAR_TYPE_TOOL_CALLS
                                : COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT;
        params.sampling.grammar = {grammar_type, chatParams.grammar};
        params.sampling.grammar_lazy = chatParams.grammar_lazy;
        for (const auto &trigger : chatParams.grammar_triggers) {
          append_chat_template_grammar_trigger(_rn_ctx->ctx, params.sampling,
                                               trigger);
        }
        has_grammar_set = true;
      }

      for (const auto &stop : chatParams.additional_stops) {
        stop_words.push_back(stop);
      }
    } else {
      auto formatted = _rn_ctx->getFormattedChat(
          json_stringify(messages), chat_template);
      params.prompt = formatted;
    }
  } else {
    params.prompt = get_option<std::string>(options, "prompt", "");
  }
  // Allow an empty prompt when running an embedding-driven TTS generation
  // (e.g. Chatterbox: the backbone has no tokenizer; text is stashed natively).
  bool embedding_mode = get_option<bool>(options, "embedding", false);
  if (params.prompt.empty() && !embedding_mode && media_paths.empty()) {
    Napi::TypeError::New(env, "Prompt is required")
        .ThrowAsJavaScriptException();
  }

  if (!has_grammar_set && !json_schema_str.empty()) {
    params.sampling.grammar = {
        COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT,
        json_schema_to_grammar(common_json::parse(json_schema_str))};
  }
  params.sampling.generation_prompt = generation_prompt;
  apply_reasoning_budget(
      options, _rn_ctx->ctx, params.sampling,
      has_jinja_chat_params ? &jinja_chat_params : nullptr);

  std::string prefill_text = get_option<std::string>(options, "prefill_text", "");

  params.n_predict = get_option<int32_t>(options, "n_predict", -1);
  params.n_keep = get_option<int32_t>(options, "n_keep", 0);
  try {
    apply_sampling_options(options, _rn_ctx->model, _rn_ctx->default_samplers,
                           params.sampling);
  } catch (const std::exception &e) {
    Napi::TypeError::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Undefined();
  }
  // Steps before the generation may end (-1: none; for TTS, the model's
  // minimum from getFormattedAudioCompletion).
  const int32_t n_min_predict =
      get_option<int32_t>(options, "n_min_predict", -1);

  // Output token embeddings during generation (TTS continuous-latent /
  // embedding-driven flows).
  params.embedding = embedding_mode;
  llama_set_embeddings(_rn_ctx->ctx, params.embedding);

  // TTS voice: a registry speaker id (-1 = none) or a builtin voice name;
  // it fills the prompt's voice markers.
  const int32_t tts_speaker_id = get_option<int32_t>(options, "speakerId", -1);
  const std::string tts_voice = get_option<std::string>(options, "voice", "");

  Napi::Function callback;
  if (info.Length() >= 2) {
    callback = info[1].As<Napi::Function>();
  }

  auto *worker =
      new LlamaCompletionWorker(info, _rn_ctx, callback, params, stop_words,
                                chat_format, generation_prompt, reasoning_format, chat_parser, media_paths,
                                _rn_ctx->has_vocoder, prefill_text,
                                n_min_predict, tts_speaker_id, tts_voice);
  worker->Queue();
  _wip = worker;
  worker->OnComplete([this]() { _wip = nullptr; });
  return worker->Promise();
}

// stopCompletion(): void
void LlamaContext::StopCompletion(const Napi::CallbackInfo &info) {
  if (_wip != nullptr) {
    _wip->SetStop();
  }
}

// tokenize(text: string, ): Promise<TokenizeResult>
Napi::Value LlamaContext::Tokenize(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "String expected").ThrowAsJavaScriptException();
  }
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed")
        .ThrowAsJavaScriptException();
  }
  auto text = info[0].ToString().Utf8Value();
  std::vector<std::string> media_paths;

  if (info.Length() >= 2 && info[1].IsArray()) {
    // Direct array format: tokenize(text, [media_paths])
    auto media_paths_array = info[1].As<Napi::Array>();
    for (size_t i = 0; i < media_paths_array.Length(); i++) {
      media_paths.push_back(media_paths_array.Get(i).ToString().Utf8Value());
    }
  }

  auto *worker = new TokenizeWorker(info, _rn_ctx, text, media_paths);
  worker->Queue();
  return worker->Promise();
}

// detokenize(tokens: number[]): Promise<string>
Napi::Value LlamaContext::Detokenize(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsArray()) {
    Napi::TypeError::New(env, "Array expected").ThrowAsJavaScriptException();
  }
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed")
        .ThrowAsJavaScriptException();
  }
  auto tokens = info[0].As<Napi::Array>();
  std::vector<int32_t> token_ids;
  for (size_t i = 0; i < tokens.Length(); i++) {
    token_ids.push_back(tokens.Get(i).ToNumber().Int32Value());
  }

  auto *worker = new DetokenizeWorker(info, _rn_ctx, token_ids);
  worker->Queue();
  return worker->Promise();
}

// embedding(text: string): Promise<EmbeddingResult>
Napi::Value LlamaContext::Embedding(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "String expected").ThrowAsJavaScriptException();
  }
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed")
        .ThrowAsJavaScriptException();
  }
  auto options = Napi::Object::New(env);
  if (info.Length() >= 2 && info[1].IsObject()) {
    options = info[1].As<Napi::Object>();
  }

  common_params embdParams;
  embdParams.embedding = true;
  embdParams.embd_normalize = get_option<int32_t>(options, "embd_normalize", 2);
  auto text = info[0].ToString().Utf8Value();
  auto *worker = new EmbeddingWorker(info, _rn_ctx, text, embdParams);
  worker->Queue();
  return worker->Promise();
}

// rerank(query: string, documents: string[], params?: object): Promise<RerankResult[]>
Napi::Value LlamaContext::Rerank(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[0].IsString() || !info[1].IsArray()) {
    Napi::TypeError::New(env, "Query string and documents array expected").ThrowAsJavaScriptException();
  }
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed")
        .ThrowAsJavaScriptException();
  }

  auto query = info[0].ToString().Utf8Value();
  auto documents_array = info[1].As<Napi::Array>();

  // Convert documents array to vector
  std::vector<std::string> documents;
  for (size_t i = 0; i < documents_array.Length(); i++) {
    documents.push_back(documents_array.Get(i).ToString().Utf8Value());
  }

  auto options = Napi::Object::New(env);
  if (info.Length() >= 3 && info[2].IsObject()) {
    options = info[2].As<Napi::Object>();
  }

  common_params rerankParams;
  rerankParams.embedding = true;
  rerankParams.embd_normalize = get_option<int32_t>(options, "normalize", -1);

  auto *worker = new RerankWorker(info, _rn_ctx, query, documents, rerankParams);
  worker->Queue();
  return worker->Promise();
}

// decide(request: DecisionRequest): Promise<DecisionResult>
Napi::Value LlamaContext::Decide(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsObject() || info[0].IsArray()) {
    Napi::TypeError::New(env, "Decision request object expected")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  // The decision runs on the completion's sequence, which starts over
  if (_wip != nullptr) {
    Napi::TypeError::New(env, "Another completion is in progress")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }

  auto *worker = new DecideWorker(info, _rn_ctx, json_stringify(info[0]));
  worker->Queue();
  return worker->Promise();
}

// saveSession(path: string): Promise<void> throws error
Napi::Value LlamaContext::SaveSession(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "String expected").ThrowAsJavaScriptException();
  }
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed")
        .ThrowAsJavaScriptException();
  }
#ifdef GGML_USE_VULKAN
  if (_rn_ctx->params.n_gpu_layers > 0) {
    Napi::TypeError::New(env, "Vulkan cannot save session")
        .ThrowAsJavaScriptException();
  }
#endif
  auto *worker = new SaveSessionWorker(info, _rn_ctx);
  worker->Queue();
  return worker->Promise();
}

// loadSession(path: string): Promise<{ count }> throws error
Napi::Value LlamaContext::LoadSession(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "String expected").ThrowAsJavaScriptException();
  }
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed")
        .ThrowAsJavaScriptException();
  }
#ifdef GGML_USE_VULKAN
  if (_rn_ctx->params.n_gpu_layers > 0) {
    Napi::TypeError::New(env, "Vulkan cannot load session")
        .ThrowAsJavaScriptException();
  }
#endif
  auto *worker = new LoadSessionWorker(info, _rn_ctx);
  worker->Queue();
  return worker->Promise();
}

// applyLoraAdapters(lora_adapters: [{ path: string, scaled: number }]): void
void LlamaContext::ApplyLoraAdapters(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed").ThrowAsJavaScriptException();
  }
  std::vector<common_adapter_lora_info> lora;
  auto lora_adapters = info[0].As<Napi::Array>();
  for (size_t i = 0; i < lora_adapters.Length(); i++) {
    auto lora_adapter = lora_adapters.Get(i).As<Napi::Object>();
    auto path = lora_adapter.Get("path").ToString().Utf8Value();
    auto scaled = lora_adapter.Get("scaled").ToNumber().FloatValue();
    common_adapter_lora_info la;
    la.path = path;
    la.scale = scaled;
    lora.push_back(la);
  }
  _rn_ctx->applyLoraAdapters(lora);
}

// removeLoraAdapters(): void
void LlamaContext::RemoveLoraAdapters(const Napi::CallbackInfo &info) {
  if (_rn_ctx) {
    _rn_ctx->removeLoraAdapters();
  }
}

// getLoadedLoraAdapters(): Promise<{ count, lora_adapters: [{ path: string,
// scaled: number }] }>
Napi::Value
LlamaContext::GetLoadedLoraAdapters(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed").ThrowAsJavaScriptException();
  }
  auto lora = _rn_ctx->getLoadedLoraAdapters();
  Napi::Array lora_adapters = Napi::Array::New(env, lora.size());
  for (size_t i = 0; i < lora.size(); i++) {
    Napi::Object lora_adapter = Napi::Object::New(env);
    lora_adapter.Set("path", lora[i].path);
    lora_adapter.Set("scaled", lora[i].scale);
    lora_adapters.Set(i, lora_adapter);
  }
  return lora_adapters;
}

// release(): Promise<void>
Napi::Value LlamaContext::Release(const Napi::CallbackInfo &info) {
  auto env = info.Env();
  if (_wip != nullptr) {
    _wip->SetStop();
  }

  // stop_processing_loop
  if (_rn_ctx && _rn_ctx->slot_manager) {
    _rn_ctx->slot_manager->stop_processing_loop();
  }

  if (_rn_ctx == nullptr) {
    auto promise = Napi::Promise::Deferred(env);
    promise.Resolve(env.Undefined());
    return promise.Promise();
  }

  auto *worker = new DisposeWorker(info, _rn_ctx, &_rn_ctx);
  worker->Queue();
  return worker->Promise();
}

void LlamaContext::releaseSync() {
  // _wip is cleared by the worker thread when it finishes, so keep our own pointer
  // the worker object itself is only deleted from the event loop, which is not running here
  auto *wip = _wip;
  if (wip != nullptr) {
    wip->SetStop();

    // the completion worker checks the stop flag once per token
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (wip->IsRunning() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  if (_rn_ctx && _rn_ctx->slot_manager) {
    _rn_ctx->slot_manager->stop_processing_loop();
  }

  if (_context_valid) {
    _context_valid->store(false);
  }

  if (_rn_ctx) {
    delete _rn_ctx;
    _rn_ctx = nullptr;
  }
}

// releaseSync(): void
// Synchronous variant of release() for process exit handlers, where no event loop is available
void LlamaContext::ReleaseSync(const Napi::CallbackInfo &info) {
  releaseSync();
}

// LlamaContext.releaseAllSync(): void
// Release every live context. Used on process exit so that no backend buffers outlive the process teardown
void LlamaContext::ReleaseAllSync(const Napi::CallbackInfo &info) {
  std::vector<LlamaContext *> contexts;
  {
    std::lock_guard<std::mutex> lock(g_contexts_mutex);
    contexts.assign(g_contexts.begin(), g_contexts.end());
  }
  for (auto *ctx : contexts) {
    ctx->releaseSync();
  }
}

// Cleanup function for the logging system
// This is exposed externally for module cleanup
extern "C" void cleanup_logging() {
  if (g_logging_enabled) {
    g_logging_enabled = false;
    g_tsfn.Release();
  }
}


// initMultimodal(options: { path: string, use_gpu?: boolean, image_min_tokens?: number, image_max_tokens?: number }): boolean
Napi::Value LlamaContext::InitMultimodal(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Object expected for mmproj path")
        .ThrowAsJavaScriptException();
  }

  auto options = info[0].As<Napi::Object>();
  auto mmproj_path = options.Get("path").ToString().Utf8Value();
  auto use_gpu = options.Get("use_gpu").ToBoolean().Value();
  int image_min_tokens = -1;
  int image_max_tokens = -1;

  if (options.Has("image_min_tokens") && options.Get("image_min_tokens").IsNumber()) {
    image_min_tokens = options.Get("image_min_tokens").ToNumber().Int32Value();
  }
  if (options.Has("image_max_tokens") && options.Get("image_max_tokens").IsNumber()) {
    image_max_tokens = options.Get("image_max_tokens").ToNumber().Int32Value();
  }

  if (mmproj_path.empty()) {
    Napi::TypeError::New(env, "mmproj path is required")
        .ThrowAsJavaScriptException();
  }

  console_log(env, "Initializing multimodal with mmproj path: " + mmproj_path);

  if (_rn_ctx->model == nullptr) {
    Napi::Error::New(env, "Model not loaded").ThrowAsJavaScriptException();
    return Napi::Boolean::New(env, false);
  }

  // Disable ctx_shift before initializing multimodal
  _rn_ctx->params.ctx_shift = false;
  bool result = _rn_ctx->initMultimodal(mmproj_path, use_gpu, image_min_tokens, image_max_tokens);
  if (!result) {
    Napi::Error::New(env, "Failed to initialize multimodal context")
        .ThrowAsJavaScriptException();
    return Napi::Boolean::New(env, false);
  }

  console_log(env, "Multimodal context initialized successfully with mmproj: " +
                       mmproj_path);
  return Napi::Boolean::New(env, true);
}

// isMultimodalEnabled(): boolean
Napi::Value LlamaContext::IsMultimodalEnabled(const Napi::CallbackInfo &info) {
  return Napi::Boolean::New(info.Env(), _rn_ctx->isMultimodalEnabled());
}

// getMultimodalSupport(): Promise<{ vision: boolean, audio: boolean }>
Napi::Value LlamaContext::GetMultimodalSupport(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  auto result = Napi::Object::New(env);

  if (_rn_ctx->isMultimodalEnabled()) {
    result.Set("vision",
               Napi::Boolean::New(env, _rn_ctx->isMultimodalSupportVision()));
    result.Set("audio", Napi::Boolean::New(env, _rn_ctx->isMultimodalSupportAudio()));
  } else {
    result.Set("vision", Napi::Boolean::New(env, false));
    result.Set("audio", Napi::Boolean::New(env, false));
  }

  return result;
}

// releaseMultimodal(): void
void LlamaContext::ReleaseMultimodal(const Napi::CallbackInfo &info) {
  _rn_ctx->releaseMultimodal();
}

// getASRCapabilities(): { maxSegmentSeconds: number }
Napi::Value LlamaContext::GetASRCapabilities(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  try {
    const auto caps = _rn_ctx->getASRCapabilities();
    auto result = Napi::Object::New(env);
    result.Set("maxSegmentSeconds",
               Napi::Number::New(env, caps.max_segment_seconds));
    return result;
  } catch (const std::exception &e) {
    Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Undefined();
  }
}

// getASRPrompt(audio: string, params?: { language?: string, prompt?: string }):
//   { system: string, user: string, media_first: boolean }
Napi::Value LlamaContext::GetASRPrompt(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "audio parameter is required")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  const auto audio = info[0].ToString().Utf8Value();
  auto options = info.Length() > 1 && info[1].IsObject()
                     ? info[1].As<Napi::Object>()
                     : Napi::Object::New(env);
  const auto language = get_option<std::string>(options, "language", "");
  const auto prompt = get_option<std::string>(options, "prompt", "");
  try {
    const auto preset = _rn_ctx->getASRPrompt(audio, language, prompt);
    auto result = Napi::Object::New(env);
    result.Set("system", Napi::String::New(env, preset.system));
    result.Set("user", Napi::String::New(env, preset.user));
    result.Set("media_first", Napi::Boolean::New(env, preset.media_first));
    return result;
  } catch (const std::exception &e) {
    Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Undefined();
  }
}

// Throws a JS error when no vocoder is loaded.
static bool require_vocoder(Napi::Env env, llama_rn_context *rn_ctx) {
  if (rn_ctx == nullptr || rn_ctx->tts_wrapper == nullptr) {
    Napi::Error::New(env, "Vocoder not initialized")
        .ThrowAsJavaScriptException();
    return false;
  }
  return true;
}

static Napi::Array speaker_infos_to_js(
    Napi::Env env, const std::vector<rnllama::llama_rn_speaker_info> &voices) {
  auto arr = Napi::Array::New(env, voices.size());
  for (size_t i = 0; i < voices.size(); i++) {
    auto v = Napi::Object::New(env);
    v.Set("name", Napi::String::New(env, voices[i].name));
    v.Set("refText", Napi::String::New(env, voices[i].ref_text));
    v.Set("isDefault", Napi::Boolean::New(env, voices[i].is_default));
    arr.Set(i, v);
  }
  return arr;
}

// initVocoder(params: { path, n_batch?, use_gpu?, kv_overrides? }): boolean
Napi::Value LlamaContext::InitVocoder(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Object is expected for vocoder options")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  auto options = info[0].As<Napi::Object>();
  auto vocoder_path = get_option<std::string>(options, "path", "");
  auto n_batch = get_option<int32_t>(options, "n_batch", _rn_ctx->params.n_batch);
  auto use_gpu =
      get_option<bool>(options, "use_gpu", _rn_ctx->params.n_gpu_layers > 0);
  if (vocoder_path.empty()) {
    Napi::TypeError::New(env, "vocoder path is required")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  // Codec GGUF metadata overrides, "KEY=TYPE:VALUE".
  std::vector<std::string> kv_overrides;
  if (options.Has("kv_overrides") && options.Get("kv_overrides").IsArray()) {
    auto arr = options.Get("kv_overrides").As<Napi::Array>();
    for (size_t i = 0; i < arr.Length(); i++) {
      kv_overrides.push_back(arr.Get(i).ToString().Utf8Value());
    }
  }
  if (_rn_ctx->has_vocoder) {
    Napi::Error::New(env,
                     "Vocoder already initialized, call releaseVocoder() first")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  bool result =
      _rn_ctx->initVocoder(vocoder_path, n_batch, use_gpu, kv_overrides);
  if (!result) {
    Napi::Error::New(env, "Failed to initialize vocoder")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  return Napi::Boolean::New(env, true);
}

// releaseVocoder(): void
void LlamaContext::ReleaseVocoder(const Napi::CallbackInfo &info) {
  _rn_ctx->releaseVocoder();
}

// isVocoderEnabled(): boolean
Napi::Value LlamaContext::IsVocoderEnabled(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  return Napi::Boolean::New(env, _rn_ctx->isVocoderEnabled());
}

// getFormattedAudioCompletion(speaker: string|null, text: string,
//                             speakerId?: number, instruct?: string): object
// `speaker` is a JSON object string ({ codec_voice } for a builtin voice) or
// empty for the model's default voice.
Napi::Value
LlamaContext::GetFormattedAudioCompletion(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 2 || !info[1].IsString()) {
    Napi::TypeError::New(env, "text parameter is required for audio completion")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  auto text = info[1].ToString().Utf8Value();
  json speaker_json = nullptr;
  if (info[0].IsString()) {
    auto speaker_str = info[0].ToString().Utf8Value();
    if (!speaker_str.empty()) {
      try {
        speaker_json = json::parse(speaker_str);
      } catch (const std::exception &e) {
        Napi::Error::New(env, std::string("Invalid speaker JSON: ") + e.what())
            .ThrowAsJavaScriptException();
        return env.Undefined();
      }
    }
  }
  int speaker_id = info.Length() > 2 && info[2].IsNumber()
                       ? info[2].ToNumber().Int32Value()
                       : -1;
  std::string instruct = info.Length() > 3 && info[3].IsString()
                             ? info[3].ToString().Utf8Value()
                             : "";

  if (!require_vocoder(env, _rn_ctx)) return env.Undefined();

  rnllama::llama_rn_audio_completion_result result_data;
  try {
    result_data = _rn_ctx->tts_wrapper->getFormattedAudioCompletion(
        _rn_ctx, speaker_json, text, speaker_id, instruct);
  } catch (const std::exception &e) {
    Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Undefined();
  }
  Napi::Object result = Napi::Object::New(env);
  result.Set("prompt", Napi::String::New(env, result_data.prompt));
  if (!result_data.grammar.empty()) {
    result.Set("grammar", Napi::String::New(env, result_data.grammar));
  }
  result.Set("embedding", Napi::Boolean::New(env, result_data.embedding));
  result.Set("flow", Napi::String::New(env, result_data.flow));
  auto completion_params = json_parse(env, result_data.completion_params.dump())
                               .As<Napi::Object>();
  if (!result_data.logit_bias.empty()) {
    auto logit_bias =
        Napi::Float32Array::New(env, result_data.logit_bias.size());
    memcpy(logit_bias.Data(), result_data.logit_bias.data(),
           result_data.logit_bias.size() * sizeof(float));
    completion_params.Set("logit_bias", logit_bias);
  }
  result.Set("completionParams", completion_params);
  return result;
}

// getTTSCapabilities(): object
Napi::Value LlamaContext::GetTTSCapabilities(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!require_vocoder(env, _rn_ctx)) return env.Undefined();
  auto caps = _rn_ctx->tts_wrapper->getTTSCapabilities(_rn_ctx);
  Napi::Object result = Napi::Object::New(env);
  result.Set("type", Napi::Number::New(env, caps.type));
  result.Set("promptKind", Napi::String::New(env, caps.prompt_kind));
  result.Set("family", Napi::String::New(env, caps.family));
  result.Set("requiresPhonemes", Napi::Boolean::New(env, caps.requires_phonemes));
  result.Set("defaultLanguage", Napi::String::New(env, caps.default_language));
  result.Set("builtinVoices", speaker_infos_to_js(env, caps.builtin_voices));
  result.Set("canSpeakerFromAudio",
             Napi::Boolean::New(env, caps.can_speaker_from_audio));
  result.Set("canTakeInstruct", Napi::Boolean::New(env, caps.can_take_instruct));
  result.Set("needsVoice", Napi::Boolean::New(env, caps.needs_voice));
  result.Set("usesRefText", Napi::Boolean::New(env, caps.uses_ref_text));
  return result;
}

// getAudioSampleRate(): number
Napi::Value LlamaContext::GetAudioSampleRate(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!require_vocoder(env, _rn_ctx)) return env.Undefined();
  return Napi::Number::New(env, _rn_ctx->tts_wrapper->getAudioSampleRate());
}

// createSpeaker(options: { pcm, sample_rate, ref_text?, emotion? }):
//   { id, family }
Napi::Value LlamaContext::CreateSpeaker(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!require_vocoder(env, _rn_ctx)) return env.Undefined();
  if (info.Length() < 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Object is expected for speaker options")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  auto options = info[0].As<Napi::Object>();

  std::vector<float> pcm;
  auto pcm_val = options.Get("pcm");
  if (pcm_val.IsTypedArray() &&
      pcm_val.As<Napi::TypedArray>().TypedArrayType() == napi_float32_array) {
    auto js_pcm = pcm_val.As<Napi::Float32Array>();
    pcm.resize(js_pcm.ElementLength());
    memcpy(pcm.data(), js_pcm.Data(), js_pcm.ElementLength() * sizeof(float));
  } else if (pcm_val.IsArray()) {
    auto js_pcm = pcm_val.As<Napi::Array>();
    pcm.resize(js_pcm.Length());
    for (size_t i = 0; i < js_pcm.Length(); i++) {
      pcm[i] = js_pcm.Get(i).ToNumber().FloatValue();
    }
  } else {
    Napi::TypeError::New(env, "pcm must be a Float32Array or number array")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  int sample_rate = get_option<int32_t>(options, "sample_rate", 0);
  auto ref_text = get_option<std::string>(options, "ref_text", "");
  bool has_emotion = options.Has("emotion") && options.Get("emotion").IsNumber();
  float emotion =
      has_emotion ? options.Get("emotion").ToNumber().FloatValue() : 0.5f;

  try {
    int id = _rn_ctx->tts_wrapper->createSpeaker(_rn_ctx, pcm, sample_rate,
                                                 ref_text, emotion, has_emotion);
    auto caps = _rn_ctx->tts_wrapper->getTTSCapabilities(_rn_ctx);
    Napi::Object result = Napi::Object::New(env);
    result.Set("id", Napi::Number::New(env, id));
    result.Set("family", Napi::String::New(env, caps.family));
    return result;
  } catch (const std::exception &e) {
    Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Undefined();
  }
}

// releaseSpeaker(id: number): void
void LlamaContext::ReleaseSpeaker(const Napi::CallbackInfo &info) {
  if (!_rn_ctx->tts_wrapper) {
    return;
  }
  if (info.Length() < 1 || !info[0].IsNumber()) {
    return;
  }
  _rn_ctx->tts_wrapper->releaseSpeaker(info[0].ToNumber().Int32Value());
}

// loadSpeaker(path: string, name?: string): { id, family }
Napi::Value LlamaContext::LoadSpeaker(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!require_vocoder(env, _rn_ctx)) return env.Undefined();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "Speaker file path is required")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  auto path = info[0].ToString().Utf8Value();
  auto name = info.Length() > 1 && info[1].IsString()
                  ? info[1].ToString().Utf8Value()
                  : std::string();
  try {
    int id = _rn_ctx->tts_wrapper->loadSpeaker(path, name);
    Napi::Object result = Napi::Object::New(env);
    result.Set("id", Napi::Number::New(env, id));
    result.Set("family", Napi::String::New(
                             env, _rn_ctx->tts_wrapper->getTTSCapabilities(_rn_ctx).family));
    return result;
  } catch (const std::exception &e) {
    Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Undefined();
  }
}

// saveSpeaker(id: number, path: string, name?: string): void
Napi::Value LlamaContext::SaveSpeaker(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!require_vocoder(env, _rn_ctx)) return env.Undefined();
  if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsString()) {
    Napi::TypeError::New(env, "Speaker id and file path are required")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  auto name = info.Length() > 2 && info[2].IsString()
                  ? info[2].ToString().Utf8Value()
                  : std::string();
  try {
    _rn_ctx->tts_wrapper->saveSpeaker(info[0].ToNumber().Int32Value(),
                                      info[1].ToString().Utf8Value(), name);
  } catch (const std::exception &e) {
    Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
  }
  return env.Undefined();
}

// listSpeakers(path: string): { name, refText, isDefault }[]
Napi::Value LlamaContext::ListSpeakers(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!require_vocoder(env, _rn_ctx)) return env.Undefined();
  if (info.Length() < 1 || !info[0].IsString()) {
    Napi::TypeError::New(env, "Speaker file path is required")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  try {
    return speaker_infos_to_js(
        env, _rn_ctx->tts_wrapper->listSpeakers(info[0].ToString().Utf8Value()));
  } catch (const std::exception &e) {
    Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Undefined();
  }
}

// decodeAudioTokens(tokens: number[]|Int32Array): Promise<Float32Array>
Napi::Value LlamaContext::DecodeAudioTokens(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1 || info[0].IsNull() || info[0].IsUndefined()) {
    Napi::TypeError::New(env, "Tokens parameter is required")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  std::vector<int32_t> tokens;
  if (info[0].IsTypedArray() &&
      info[0].As<Napi::TypedArray>().TypedArrayType() == napi_int32_array) {
    auto js_tokens = info[0].As<Napi::Int32Array>();
    tokens.resize(js_tokens.ElementLength());
    memcpy(tokens.data(), js_tokens.Data(),
           js_tokens.ElementLength() * sizeof(int32_t));
  } else if (info[0].IsArray()) {
    auto js_tokens = info[0].As<Napi::Array>();
    for (size_t i = 0; i < js_tokens.Length(); i++) {
      tokens.push_back(js_tokens.Get(i).ToNumber().Int32Value());
    }
  } else {
    Napi::TypeError::New(env, "Tokens must be an number array or a Int32Array")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }

  auto *worker = new DecodeAudioTokenWorker(info, _rn_ctx, tokens);
  worker->Queue();
  return worker->Promise();
}

// decodeAudioLatents(latents: number[]|Float32Array): Promise<Float32Array>
Napi::Value LlamaContext::DecodeAudioLatents(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (info.Length() < 1) {
    Napi::TypeError::New(env, "Latents parameter is required")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
  std::vector<float> latents;
  if (info[0].IsTypedArray() &&
      info[0].As<Napi::TypedArray>().TypedArrayType() == napi_float32_array) {
    auto js_latents = info[0].As<Napi::Float32Array>();
    latents.resize(js_latents.ElementLength());
    memcpy(latents.data(), js_latents.Data(),
           js_latents.ElementLength() * sizeof(float));
  } else if (info[0].IsArray()) {
    auto js_latents = info[0].As<Napi::Array>();
    latents.resize(js_latents.Length());
    for (size_t i = 0; i < js_latents.Length(); i++) {
      latents[i] = js_latents.Get(i).ToNumber().FloatValue();
    }
  } else {
    Napi::TypeError::New(env, "Latents must be a number array or a Float32Array")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }

  auto *worker =
      new DecodeAudioTokenWorker(info, _rn_ctx, std::move(latents));
  worker->Queue();
  return worker->Promise();
}

// clearCache(clearData?: boolean): void
void LlamaContext::ClearCache(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();
  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed").ThrowAsJavaScriptException();
    return;
  }
  if (_rn_ctx->completion != nullptr && _rn_ctx->completion->is_predicting) {
    Napi::TypeError::New(env, "Cannot clear cache while completion is in progress")
        .ThrowAsJavaScriptException();
    return;
  }

  bool clear_data = false;
  if (info.Length() >= 1 && info[0].IsBoolean()) {
    clear_data = info[0].ToBoolean().Value();
  }

  _rn_ctx->clearCache(clear_data);
}

// bench(pp: number, tg: number, pl: number, nr: number): Promise<BenchResult>
Napi::Value LlamaContext::Bench(const Napi::CallbackInfo &info) {
  Napi::Env env = info.Env();

  if (info.Length() < 4) {
    Napi::TypeError::New(env, "Expected 4 arguments: pp, tg, pl, nr")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }

  if (!_rn_ctx) {
    Napi::TypeError::New(env, "Context is disposed").ThrowAsJavaScriptException();
    return env.Undefined();
  }

  if (!_rn_ctx->completion) {
    Napi::TypeError::New(env, "Completion context not initialized")
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }

  int pp = info[0].ToNumber().Int32Value();
  int tg = info[1].ToNumber().Int32Value();
  int pl = info[2].ToNumber().Int32Value();
  int nr = info[3].ToNumber().Int32Value();

  json result;
  try {
    result = _rn_ctx->completion->bench(pp, tg, pl, nr);
  } catch (const std::exception &e) {
    Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Undefined();
  }

  // Convert the JSON result to an object
  try {
    const auto &parsed = result;
    Napi::Object benchResult = Napi::Object::New(env);

    benchResult.Set("nKvMax", Napi::Number::New(env, parsed["n_kv_max"].get<int>()));
    benchResult.Set("nBatch", Napi::Number::New(env, parsed["n_batch"].get<int>()));
    benchResult.Set("nUBatch", Napi::Number::New(env, parsed["n_ubatch"].get<int>()));
    benchResult.Set("flashAttn", Napi::Number::New(env, parsed["flash_attn"].get<int>()));
    benchResult.Set("isPpShared", Napi::Boolean::New(env, parsed["is_pp_shared"].get<int>() != 0));
    benchResult.Set("nGpuLayers", Napi::Number::New(env, parsed["n_gpu_layers"].get<int>()));
    benchResult.Set("nThreads", Napi::Number::New(env, parsed["n_threads"].get<int>()));
    benchResult.Set("nThreadsBatch", Napi::Number::New(env, parsed["n_threads_batch"].get<int>()));
    benchResult.Set("pp", Napi::Number::New(env, parsed["pp"].get<int>()));
    benchResult.Set("tg", Napi::Number::New(env, parsed["tg"].get<int>()));
    benchResult.Set("pl", Napi::Number::New(env, parsed["pl"].get<int>()));
    benchResult.Set("nKv", Napi::Number::New(env, parsed["n_kv"].get<int>()));
    benchResult.Set("tPp", Napi::Number::New(env, parsed["t_pp"].get<double>()));
    benchResult.Set("speedPp", Napi::Number::New(env, parsed["speed_pp"].get<double>()));
    benchResult.Set("tTg", Napi::Number::New(env, parsed["t_tg"].get<double>()));
    benchResult.Set("speedTg", Napi::Number::New(env, parsed["speed_tg"].get<double>()));
    benchResult.Set("t", Napi::Number::New(env, parsed["t"].get<double>()));
    benchResult.Set("speed", Napi::Number::New(env, parsed["speed"].get<double>()));

    return benchResult;
  } catch (const std::exception &e) {
    Napi::Error::New(env, std::string("Failed to parse benchmark result: ") + e.what())
        .ThrowAsJavaScriptException();
    return env.Undefined();
  }
}
