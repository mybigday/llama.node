import path from 'path'
import fs from 'fs'
import { loadModel } from '../lib'

jest.setTimeout(180000)

const file = (name: string) => path.resolve(__dirname, name)
const audio = file('./jfk.wav')

test('speech-to-text needs an audio projector', async () => {
  const model = await loadModel({
    model: file('./tiny-random-llama.gguf'),
    n_gpu_layers: 0,
  })
  try {
    await expect(model.getASRCapabilities()).rejects.toThrow(
      'Multimodal audio is not enabled',
    )
    await expect(model.getFormattedASRCompletion({ audio })).rejects.toThrow(
      'Multimodal audio is not enabled',
    )
  } finally {
    await model.release()
  }
})

// Local only, the models are not downloaded by scripts/download-test-models.js:
// ggml-org/Qwen3-ASR-0.6B-GGUF, ggml-org/cohere-transcribe-2.0-nano-GGUF
const models = [
  { name: 'Qwen3-ASR-0.6B-Q8_0.gguf', maxSegmentSeconds: 0 },
  { name: 'cohere-transcribe-2.0-nano-Q8_0.gguf', maxSegmentSeconds: 35 },
]

models.forEach(({ name, maxSegmentSeconds }) => {
  const exists = fs.existsSync(file(name)) && fs.existsSync(file(`mmproj-${name}`))
  ;(exists ? test : test.skip)(`speech-to-text with ${name}`, async () => {
    const model = await loadModel({
      model: file(name),
      n_gpu_layers: 0,
      n_ctx: 2048,
      n_ubatch: 2048,
      n_batch: 2048,
    })
    try {
      model.initMultimodal({ path: file(`mmproj-${name}`), use_gpu: false })
      expect(await model.getASRCapabilities()).toEqual({ maxSegmentSeconds })

      const { completionParams } = await model.getFormattedASRCompletion({
        audio: `file://${audio}`,
        language: 'en',
      })
      expect(completionParams.media_paths).toEqual([audio])

      const options = {
        ...completionParams,
        temperature: 0,
        xtc_probability: 0, // random otherwise
        n_predict: 128,
      }
      const single = await model.completion(options)
      expect(single.content).toMatch(/ask not what your country can do for you/i)

      await model.parallel.enable({ n_parallel: 1, n_batch: 2048 })
      const { promise } = await model.parallel.completion(options)
      expect((await promise).content).toBe(single.content)
    } finally {
      if (model.parallel.isEnabled()) model.parallel.disable()
      await model.release()
    }
  })
})
