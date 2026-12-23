#include "common.hpp"
#include "tools/mtmd/mtmd.h"
#include "rn-llama.h"
#include "rn-completion.h"
#include "rn-tts.h"
#include "rn-slot.h"
#include "rn-slot-manager.h"
#include <atomic>
#include <memory>

using namespace rnllama;

class LlamaCompletionWorker;

struct vocoder_context {
  common_params params;
  std::shared_ptr<llama_model> model;
  std::shared_ptr<llama_context> context;
};

class LlamaContext : public Napi::ObjectWrap<LlamaContext> {
public:
  LlamaContext(const Napi::CallbackInfo &info);
  ~LlamaContext();
  static void ToggleNativeLog(const Napi::CallbackInfo &info);
  static Napi::Value ModelInfo(const Napi::CallbackInfo &info);
  static Napi::Value GetBackendDevicesInfo(const Napi::CallbackInfo &info);
  static void Init(Napi::Env env, Napi::Object &exports);

private:
  template <auto method> auto CallInstance(const Napi::CallbackInfo &info);
  template <auto method> static auto CallStatic(const Napi::CallbackInfo &info);
  template <auto method> Napi::Value CallPromise(const Napi::CallbackInfo &info);
  template <auto method> static PropertyDescriptor PromiseMethod(const char *name);
  template <auto method> static PropertyDescriptor Method(const char *name);

  Napi::Value GetSystemInfo(const Napi::CallbackInfo &info);
  Napi::Value GetModelInfo(const Napi::CallbackInfo &info);
  Napi::Value GetUsedDevices(const Napi::CallbackInfo &info);
  Napi::Value GetFormattedChat(const Napi::CallbackInfo &info);
  Napi::Value Completion(const Napi::CallbackInfo &info);
  void StopCompletion(const Napi::CallbackInfo &info);
  Napi::Value Tokenize(const Napi::CallbackInfo &info);
  Napi::Value Detokenize(const Napi::CallbackInfo &info);
  Napi::Value Embedding(const Napi::CallbackInfo &info);
  Napi::Value Rerank(const Napi::CallbackInfo &info);
  Napi::Value Decide(const Napi::CallbackInfo &info);
  Napi::Value SaveSession(const Napi::CallbackInfo &info);
  Napi::Value LoadSession(const Napi::CallbackInfo &info);
  void ApplyLoraAdapters(const Napi::CallbackInfo &info);
  void RemoveLoraAdapters(const Napi::CallbackInfo &info);
  Napi::Value GetLoadedLoraAdapters(const Napi::CallbackInfo &info);
  Napi::Value Release(const Napi::CallbackInfo &info);
  void ReleaseSync(const Napi::CallbackInfo &info);
  static void ReleaseAllSync(const Napi::CallbackInfo &info);

  // Multimodal methods
  Napi::Value InitMultimodal(const Napi::CallbackInfo &info);
  Napi::Value IsMultimodalEnabled(const Napi::CallbackInfo &info);
  Napi::Value GetMultimodalSupport(const Napi::CallbackInfo &info);
  void ReleaseMultimodal(const Napi::CallbackInfo &info);

  // Speech-to-text methods
  Napi::Value GetASRCapabilities(const Napi::CallbackInfo &info);
  Napi::Value GetASRPrompt(const Napi::CallbackInfo &info);

  // TTS methods
  Napi::Value InitVocoder(const Napi::CallbackInfo &info);
  void ReleaseVocoder(const Napi::CallbackInfo &info);
  Napi::Value IsVocoderEnabled(const Napi::CallbackInfo &info);
  Napi::Value GetFormattedAudioCompletion(const Napi::CallbackInfo &info);
  Napi::Value GetTTSCapabilities(const Napi::CallbackInfo &info);
  Napi::Value GetAudioSampleRate(const Napi::CallbackInfo &info);
  Napi::Value CreateSpeaker(const Napi::CallbackInfo &info);
  void ReleaseSpeaker(const Napi::CallbackInfo &info);
  Napi::Value LoadSpeaker(const Napi::CallbackInfo &info);
  Napi::Value SaveSpeaker(const Napi::CallbackInfo &info);
  Napi::Value ListSpeakers(const Napi::CallbackInfo &info);
  Napi::Value DecodeAudioTokens(const Napi::CallbackInfo &info);
  Napi::Value DecodeAudioLatents(const Napi::CallbackInfo &info);

  // Parallel decoding methods
  Napi::Value EnableParallelMode(const Napi::CallbackInfo &info);
  void DisableParallelMode(const Napi::CallbackInfo &info);
  Napi::Value QueueCompletion(const Napi::CallbackInfo &info);
  Napi::Value QueueEmbedding(const Napi::CallbackInfo &info);
  Napi::Value QueueRerank(const Napi::CallbackInfo &info);
  Napi::Value QueueDecide(const Napi::CallbackInfo &info);
  void CancelRequest(const Napi::CallbackInfo &info);
  Napi::Value GetParallelStatus(const Napi::CallbackInfo &info);
  Napi::Value SubscribeParallelStatus(const Napi::CallbackInfo &info);
  void UnsubscribeParallelStatus(const Napi::CallbackInfo &info);

  // Cache management
  void ClearCache(const Napi::CallbackInfo &info);

  // Benchmarking
  Napi::Value Bench(const Napi::CallbackInfo &info);

  std::string _info;
  std::vector<std::string> _used_devices;
  Napi::Object _meta;
  LlamaCompletionWorker *_wip = nullptr;

  // Use rn-llama context instead of direct llama.cpp types
  llama_rn_context *_rn_ctx = nullptr;

  void releaseSync();

  // Validity flag for async callbacks to prevent use-after-free
  // Shared pointer ensures callbacks can safely check if context is still alive
  std::shared_ptr<std::atomic<bool>> _context_valid;

  // Progress callback support for model loading
  Napi::ThreadSafeFunction _progress_tsfn;
};
