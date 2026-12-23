## Project Overview

llama.node is a Node.js binding for llama.cpp, designed to maintain API compatibility with llama.rn (the React Native binding). This project enables local LLM inference in Node.js with support for:

- Multiple platforms: macOS (arm64/x64), Windows (x64/arm64), Linux (x64/arm64)
- GPU acceleration: Metal (macOS), Vulkan, CUDA
- Web platform support: WebAssembly CPU and optional WebGPU via the optional `@fugood/node-llama-wasm` package; browser consumers can import `@fugood/llama.node`
- Multimodal support: vision and audio processing
- Text-to-speech (TTS) with vocoder models
- LoRA adapters for model fine-tuning
- Session save/load for context persistence
- Embeddings and reranking capabilities
- Speech-to-text (`getFormattedASRCompletion()`) with ASR models through an audio projector
- Typed decision models (`decide()`): `choice` / `score` / `noul` answers with calibrated probabilities

## Architecture

### Native Binding Layer (C++)

The codebase uses N-API to bridge Node.js and llama.cpp:

- **src/addons.cc**: Entry point that registers the LlamaContext class
- **src/LlamaContext.cpp/h**: Main context class exposing all llama.cpp functionality
- **src/llama.rn/cpp/**: Shared implementation from the llama.rn submodule, compiled in place
  - `rn-llama.cpp/h`: Core llama context wrapper
  - `rn-completion.cpp/h`: Completion logic
  - `rn-slot.cpp/h`, `rn-slot-manager.cpp/h`: Parallel decoding / slot queueing
  - `rn-mtmd.hpp`: Multimodal (vision/audio) support
  - `rn-tts.cpp/h`: Text-to-speech functionality (experimental, codec.cpp-based)
  - `jsi/`: React Native JSI glue, not built by llama.node
- **src/llama.rn/vendor/**: Dependencies vendored by llama.rn in upstream layout
  (no nested submodules; see `src/llama.rn/vendor/README.md`)
  - `llama.cpp/`: llama.cpp pinned by `vendor/VERSIONS`, with llama.rn's patches
    (`src/llama.rn/scripts/patches/llama.cpp/`, including the `barbet`
    BlueMagpie-TTS architecture) already applied. It carries upstream's CMake
    project files, all of `common/` and the CUDA/Vulkan/WebGPU backends so
    llama.node can build it with `add_subdirectory()`
  - `codec.cpp/`: [codec.cpp](https://github.com/mybigday/codec.cpp) —
    vocoder/codec models and audio-LM drivers for the TTS families
    (WavTokenizer, DAC, Mimi, NeuCodec, SNAC, S3G, AudioVAE, ...)

### Worker Pattern

All async operations use N-API AsyncWorker to avoid blocking the event loop:

- **DisposeWorker**: Cleanup/release of llama context
- **LlamaCompletionWorker**: Text generation with streaming callbacks
- **TokenizeWorker/DetokenizeWorker**: Token conversion
- **EmbeddingWorker**: Generate embeddings
- **RerankWorker**: Document reranking
- **DecideWorker**: Typed decisions (`decide()`, TypeSafe `/v1/systemone` request/response)
- **LoadSessionWorker/SaveSessionWorker**: Context state persistence
- **DecodeAudioTokenWorker**: TTS audio token / continuous-latent decoding

### TypeScript API Layer (lib/)

- **lib/binding.ts**: TypeScript types for the native module
- **lib/index.ts**: High-level API wrapper with `LlamaContextWrapper` class
  - Handles multimodal content transformation (images, audio)
  - Manages Jinja template formatting for chat
  - Provides logging infrastructure
  - Module caching and variant loading

### WebAssembly API Layer (packages/node-llama-wasm/)

- **packages/node-llama-wasm/index.js**: Browser-facing API compatible with the high-level llama.node wrapper where web constraints allow
- **packages/node-llama-wasm/worker.js**: Dedicated Web Worker runtime used by default to keep all heavy WASM calls off the browser UI thread
- **packages/node-llama-wasm/wasm/**: Generated WASM artifacts are written here during build and are ignored except for `.gitkeep`
- **lib/browser.mjs**: Root package browser entry that re-exports `@fugood/node-llama-wasm`, so browser apps can keep importing `@fugood/llama.node`
- **src/wasm/llama-node-wasm.cpp**: C ABI bridge that exposes llama.node actions to Emscripten
- **src/wasm/CMakeLists.txt**: Emscripten build configuration for CPU, CPU pthreads, and WebGPU artifacts

The web package supports URL model loading by default, session save as `ArrayBuffer`, session load from URL/Blob/ArrayBuffer/typed array, and browser model-size checks for the 2 GB WebAssembly ArrayBuffer limit.

### Build System

- **CMakeLists.txt**: Builds native addon, links llama.cpp, codec.cpp and rn-llama sources
- **src/llama.rn/**: llama.rn submodule (shared implementation + vendored llama.cpp/codec.cpp); the only submodule
- **src/wasm/**: Emscripten-specific WASM build target
- **scripts/build-wasm-package.js**: Builds WASM artifacts into `packages/node-llama-wasm/wasm/`
- **cmake/cuda-shards.cmake**: Lets CI compile the ggml-cuda kernels in slices on several machines (see Release Builds)
- Platform-specific prebuilt packages: `@fugood/node-llama-{platform}-{arch}[-variant]`
- Browser package: `@fugood/node-llama-wasm` (listed as an optional dependency of `@fugood/llama.node`)

There is no copy step and no symbol renaming: llama.rn dropped its `lm_ggml`
prefixes, so `src/llama.rn/cpp/*` and `src/llama.rn/vendor/*` are compiled
directly. Both CMake projects (`CMakeLists.txt`, `src/wasm/CMakeLists.txt`)
`git apply` `scripts/llama.cpp.patch` onto `src/llama.rn/vendor/llama.cpp` at
configure time. That patch holds only the llama.node-specific changes on top of
llama.rn's already-patched tree (Windows `ws2_32` link, MSVC ARM flags, Vulkan
shader-gen cross-compile, `std::stringstream`-free code paths and synchronous
logging for the WASM build, Hexagon session memory on Linux, and `_` /
multi-line alternates in GBNF for the rn-tts grammars). To change it, edit the
vendored file in place and run `scripts/regenerate-patch.sh`. Changes that
llama.rn also needs belong in llama.rn's `scripts/patches/llama.cpp/` instead.

Bumping llama.cpp means bumping the llama.rn submodule (llama.rn pins llama.cpp
in `vendor/VERSIONS`), then running `scripts/generate-version.sh` to refresh
`lib/version.ts` and checking that `scripts/llama.cpp.patch` still applies.

## Common Development Commands

### Building

```bash
# Bootstrap: init the llama.rn submodule and install dependencies
npm run bootstrap

# Build native addon (requires cmake-js)
npm run build-native

# Build TypeScript
npm run build-js

# Build WASM CPU artifact
npm run build-wasm

# Build WASM in Docker (uses native arm64 emsdk image on Apple Silicon)
npm run build-wasm-docker

# Build WASM WebGPU artifact
npm run build-wasm -- --webgpu

# Serve the browser WASM test page
npm run serve-wasm-test

# Type checking
npm run typecheck

# Clean build artifacts
npm run clean
```

### Testing

```bash
# Run all tests (downloads models first if needed)
npm test

# Run specific test file
npx jest test/index.test.ts

# Run tests with specific pattern
npx jest --testNamePattern="tokenize"
```

### Package Management

```bash
# Build packages for distribution
npm run build-native  # with TO_PACKAGE=1 and VARIANT set
npm run build-wasm    # run inside an activated Emscripten SDK
npm run build-wasm-docker  # Docker helper; arm64 hosts use emscripten/emsdk:4.0.14-arm64

# Publish if version changed
npm run publish-if-need
```

### Release Builds

`.github/workflows/build-release.yml` builds every package (`release.yml` calls it on a `v*` tag, then publishes the root package). Run it by hand with `gh workflow run build-release.yml --ref <branch> -f target=win32-x64-cuda` to build one package (`target` is a glob over the package name without `node-llama-`) without publishing.

- `build`: one job per native package, running `scripts/prepare-*` and `scripts/build-*`
- `cuda-objects-*` / `build-cuda-*`: the CUDA packages. ggml-cuda is ~150 nvcc translation units, each compiled once per GPU architecture (about one core-hour per architecture), so `cuda-objects-*` jobs compile one slice of them each (`build-linux.sh --cuda-shard 2/3`, `build-windows.ps1 -cudaShard 2/8`) and upload the objects, and `build-cuda-*` build the rest and link the package from the objects of every slice (`--cuda-objects <dir>` / `-cudaObjects <dir>`). The number of slices is the `cuda-shard` list of the job. Any slice count gives the same package; a variant moved back to the matrix of `build` is built on one runner
- `build-wasm` / `package-wasm`: one job per WASM artifact, then one that assembles and publishes the package
- `.github/actions/setup-cuda`: installs the CUDA toolkit components a Windows build needs from NVIDIA's redistributable archives, pinned with checksums in `redist-<version>.json` next to it. To change the CUDA version, add that file for the new release (from NVIDIA's `redistrib_<version>.json`) and set `cuda-version` in the workflow

## Key Implementation Details

### Model Loading

Models are loaded through `loadModel()` which:
1. Loads the appropriate native module variant (default/vulkan/cuda)
2. Creates a native `LlamaContext` with the specified options
3. Wraps it in `LlamaContextWrapper` for high-level API
4. Returns the wrapper with methods for completion, embedding, etc.

For the web package, `loadModel()`:
1. Fetches model URLs into the Emscripten virtual filesystem by default, reusing browser Cache Storage for repeated URL downloads when available
2. Chooses CPU, CPU pthreads, or WebGPU artifacts from `packages/node-llama-wasm/wasm/`
3. Runs the runtime in `worker.js` by default so API calls do not block the UI thread
4. Uses `n_gpu_layers > 0` to opt into WebGPU
5. Uses the threaded CPU artifact when `SharedArrayBuffer` is available and the page is `crossOriginIsolated`
6. Defaults CPU `n_threads` to `min(4, navigator.hardwareConcurrency)` unless explicitly overridden

### Completion Flow

1. User calls `context.completion(options, callback)`
2. Options are parsed, including:
   - Prompt or messages (formatted with chat template if needed)
   - Sampling parameters (temperature, top_k, etc.)
   - Response format (text/json_schema/json_object)
   - Grammar constraints, tool definitions
3. `LlamaCompletionWorker` is queued with an async task
4. During generation, streaming callbacks fire for each token
5. Final result includes text, timings, and metadata

### Multimodal Support

Images and audio are handled via the MTMD (multimodal) wrapper:
- `initMultimodal({ path, use_gpu })` loads mmproj file
- Messages with image_url or input_audio content parts are transformed
- Media paths are replaced with `<__media__>` markers
- The MTMD system processes media before text generation
- `video_url` parts are decoded through mtmd's `mtmd_helper_video_decoder` hook:
  - macOS: llama.rn's AVFoundation decoder (`src/llama.rn/ios/rnllama/rn-video.mm`, built by `CMakeLists.txt`)
  - Web: the page samples frames with `HTMLVideoElement` (`packages/node-llama-wasm/index.js`) into a frame pack read by `src/wasm/video-frames.cpp`, which is linked as mtmd's built-in decoder
  - Linux / Windows: not supported yet (`lib/utils.ts` rejects `video_url`)

### Chat Templating

Two template engines are supported:
- **llama-chat**: Classic llama.cpp chat formatting
- **Jinja**: Full Jinja2 template support via llama.cpp's jinja engine
  - Supports tool calling, reasoning, response formats
  - Automatically handles grammar generation for JSON schemas

### Logging

Native llama.cpp logs can be captured:
```javascript
await toggleNativeLog(true)
const listener = addNativeLogListener((level, text) => {
  console.log(`[${level}] ${text}`)
})
```

Uses ThreadSafeFunction to safely callback from C++ threads.

### GPU Acceleration

Controlled via `n_gpu_layers` option:
- macOS: Metal is default (when n_gpu_layers > 0)
- Windows/Linux: Requires vulkan or cuda variant
- Set `lib_variant` to 'vulkan' or 'cuda' when loading model
- Web: WebGPU is selected with `n_gpu_layers > 0` in `@fugood/node-llama-wasm`; it requires `navigator.gpu` and WebAssembly JSPI support

### Session Management

Save/load KV cache state for context persistence:
```javascript
await context.saveSession('session.bin')
await context.loadSession('session.bin')
```

Note: Vulkan backend does not support session save/load.

In the web package, `saveSession()` returns an `ArrayBuffer`. `loadSession()` accepts a URL, `Blob`, `ArrayBuffer`, or typed array. URL downloads for models, sessions, mmproj files, and media are saved in browser Cache Storage by default. Use `wasm: { cacheDownloads: false }` to force network fetches, `wasm.cacheName` to isolate a cache, or `clearWasmDownloadCache()` to clear the default cache. The `loadModel()` progress callback receives the numeric percentage plus an optional detail object with `source: 'network' | 'cache' | 'memory' | 'buffer'`; use it to avoid labeling cache hits as downloads.

### WASM Threading and UI Responsiveness

The web package defaults to a dedicated Worker runtime. All heavy methods should stay off the main thread, including:
- `loadModel()`
- `completion()`
- `tokenize()` / `detokenize()`
- `saveSession()` / `loadSession()`
- `embedding()` / `rerank()`
- `initMultimodal()` media/projector staging
- `bench()`

On isolated pages with `SharedArrayBuffer`, CPU uses the pthread artifact and `n_threads` defaults to a conservative capped value. Use:
- `wasm: { threads: false }` to force the single-thread CPU artifact
- `wasm: { maxThreads: 8 }` to raise the automatic thread cap
- `wasm: { cacheDownloads: false }` to bypass browser Cache Storage for URL sources
- `n_threads` to set an explicit thread count
- `wasm: { worker: false }` only for direct Emscripten/module debugging

## Testing Considerations

- Test models are cached in `test/*.gguf` (downloaded on first test run)
- Models used: tiny-random-llama, flan-t5-small, bge-small-en, Qwen3-0.6B, Soprano-1.1-80M (+ codec, smallest TTS pair), Julia-1 (typed decision model)
- Tests verify: completion, streaming, tokenization, embeddings, multimodal, TTS, typed decisions
- Use `vocab_only: true` for fast model info/tokenization tests without loading full model
- Browser WASM test page: `test/web/llama-node-wasm.html`
- Serve WASM tests with `npm run serve-wasm-test` and open `http://localhost:8088/test/web/llama-node-wasm.html`
- The WASM HTML test should validate Gemma 3 270M via URL for load, UI responsiveness, tokenize/detokenize, session save/load, completion, and tool-call formatting/parsing
- For CPU/WebGPU perf checks, compare `context.bench()` with `n_gpu_layers: 0` versus `n_gpu_layers > 0`; CPU should use reasonable `n_threads` on isolated pages

## Debugging

### Common Issues

1. **Build failures**: Ensure the llama.rn submodule is initialized (`git submodule update --init src/llama.rn`)
2. **`scripts/llama.cpp.patch` does not match**: the llama.rn submodule moved; re-apply the llama.node hunks onto `src/llama.rn/vendor/llama.cpp` and run `scripts/regenerate-patch.sh`
3. **GPU not working**: Check `lib_variant` matches your hardware (vulkan/cuda)
4. **Session load fails**: Vulkan doesn't support sessions; use default or cuda variant
5. **Context shifting**: Disable with `ctx_shift: false` if using multimodal
6. **WASM threads not used**: Ensure the page is served with COOP/COEP headers so `crossOriginIsolated === true`; `scripts/serve-wasm-test.js` sets these headers
7. **WASM pthread artifact hangs**: Check that `mainScriptUrlOrBlob` points to `llama-node.threads.js` when loading the threaded artifact
8. **WebGPU unavailable**: Confirm the browser supports `navigator.gpu`, WebAssembly JSPI, and that the WebGPU artifact was built with `npm run build-wasm -- --webgpu`
9. **Model too large in browser**: Split GGUF files at or above the 2 GB WebAssembly ArrayBuffer limit and load the first split URL
10. **Unexpected stale web model/session URL bytes**: Call `clearWasmDownloadCache()` from `@fugood/node-llama-wasm`, use a new `wasm.cacheName`, or pass `wasm: { cacheDownloads: false }` while debugging.
11. **Slow Docker WASM builds on Apple Silicon**: Use `npm run build-wasm-docker`; it selects `emscripten/emsdk:4.0.14-arm64` instead of running the amd64 image under emulation. Override with `EMSCRIPTEN_IMAGE` or `EMSCRIPTEN_PLATFORM` when needed.

### Debug Build

```bash
CMAKE_BUILD_TYPE=Debug npm run build-native
```

### Useful File Locations

- Native addon source: `src/*.cpp`, `src/*.h`
- Shared rn-llama code: `src/llama.rn/cpp/` (submodule, change it in llama.rn)
- Vendored llama.cpp / codec.cpp: `src/llama.rn/vendor/` (submodule; llama.node-only changes go through `scripts/llama.cpp.patch`)
- TypeScript API: `lib/index.ts`, `lib/binding.ts`
- Tests: `test/*.test.ts`
- Build scripts: `scripts/*.js`
- CMake config: `CMakeLists.txt`
- WASM bridge: `src/wasm/llama-node-wasm.cpp`
- WASM package: `packages/node-llama-wasm/`
- WASM browser test: `test/web/llama-node-wasm.html`

## Relationship with llama.rn

This project shares core implementation with llama.rn to maintain API compatibility:
- rn-llama sources and the vendored llama.cpp/codec.cpp are compiled straight from the llama.rn submodule
- APIs should match llama.rn as closely as possible
- Divergences only where platform differences require it (e.g., Node.js vs React Native)

## Platform-Specific Notes

### macOS
- Metal GPU acceleration available on arm64
- x64 is CPU only
- Default variant includes Metal support

### Windows
- CPU, Vulkan, and CUDA (x64 only) variants available
- Requires Visual Studio build tools

### Linux
- CPU, Vulkan, and CUDA variants available
- CUDA support: x86_64 (capability 8.9), arm64 (capability 8.7)

### Web
- CPU WASM is available in `@fugood/node-llama-wasm`
- CPU pthreads require `SharedArrayBuffer` and `crossOriginIsolated`
- WebGPU is opt-in with `n_gpu_layers > 0`
- The browser package preserves the Node API shape where possible but uses URLs, Blobs, ArrayBuffers, and the Emscripten virtual filesystem instead of native file paths
