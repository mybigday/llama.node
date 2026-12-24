import path from 'path'
import waitForExpect from 'wait-for-expect'
import {
  loadModel,
  loadLlamaModelInfo,
  toggleNativeLog,
  addNativeLogListener,
  getBackendDevicesInfo,
  type JinjaFormattedChatResult,
} from '../lib'

const filterCompletionResult = (result: any) => {
  return {
    ...result,
    content: '<removed>',
    timings: `Timings: (${Object.keys(result.timings).length}) keys`,
  }
}

test('basic completion', async () => {
  let tokens = ''
  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
  })
  const info = model.getModelInfo()
  expect(info).toMatchSnapshot('model info')
  const result = await model.completion(
    {
      prompt: 'My name is Merve and my favorite',
      temperature: 0,
      n_predict: 10,
      seed: 0,
    },
    (data) => {
      expect(data).toMatchObject({ token: expect.any(String) })
      tokens += data.token
    },
  )
  expect(filterCompletionResult(result)).toMatchSnapshot()
  await waitForExpect(() => {
    expect(tokens).toBe(result.text)
    expect(result.content).toBe(result.text)
  })
  await model.saveSession(path.resolve(__dirname, './tmp.sess'))
  await model.loadSession(path.resolve(__dirname, './tmp.sess'))
  await model.release()
}, 60000)

test('completion with t5-like model', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './flan-t5-small.Q4_0.gguf'),
  })
  {
    // First run
    const result = await model.completion({
      prompt: 'translate English to German: How old are you?',
      n_predict: 16,
      seed: 0,
    })
    // T5 model output varies across platforms (macOS vs Linux),
    // so we only assert on stable fields
    expect(result.context_full).toBe(false)
    expect(result.truncated).toBe(false)
    expect(result.text.length).toBeGreaterThan(0)
    expect(result.tokens_predicted).toBeGreaterThan(0)
    expect(result.tokens_evaluated).toBeGreaterThan(0)
  }
  {
    // Second run
    const result = await model.completion({
      prompt: 'translate English to German: This is a test',
      n_predict: 16,
      seed: 0,
    })
    expect(result.context_full).toBe(false)
    expect(result.truncated).toBe(false)
    expect(result.text.length).toBeGreaterThan(0)
    expect(result.tokens_predicted).toBeGreaterThan(0)
    expect(result.tokens_evaluated).toBeGreaterThan(0)
  }
  await model.release()
})

test('unsupported legacy chat template reports an error to each caller', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
    n_gpu_layers: 0,
  })
  const messages = [{ role: 'user', content: 'Hello' }]
  const template = 'CUSTOM {{ messages[0].content }}'
  const error = /this custom template is not supported/

  try {
    expect(() =>
      model.getFormattedChat(messages, template, { jinja: false }),
    ).toThrow(error)
    await expect(
      model.completion({ messages, chat_template: template, jinja: false }),
    ).rejects.toThrow(error)
    expect(model.getFormattedChat(messages, 'chatml', { jinja: false }).prompt)
      .toContain('Hello')
  } finally {
    await model.release()
  }
})

test('completion with response_format', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
  })
  expect(
    filterCompletionResult(
      await model.completion({
        temperature: 0,
        max_length: 100,
        n_predict: 5,
        seed: 0,
        prompt: 'My name is Merve and my favorite',
        response_format: {
          type: 'json_schema',
          json_schema: {
            schema: {
              type: 'object',
              properties: {
                name: { type: 'string' },
                age: { type: 'number' },
              },
              required: ['name', 'age'],
            },
            strict: true,
          },
        },
      }),
    ),
  ).toMatchSnapshot('json_schema')
  expect(
    filterCompletionResult(
      await model.completion({
        temperature: 0,
        max_length: 100,
        n_predict: 5,
        seed: 0,
        prompt: 'My name is Merve and my favorite',
        response_format: {
          type: 'json_object',
        },
      }),
    ),
  ).toMatchSnapshot('json_object')
  await model.release()
})

test('chat template grammar starts after the generation prompt', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './Qwen3-0.6B-Q6_K.gguf'),
    n_ctx: 512,
    n_gpu_layers: 0,
  })
  try {
    const messages = [
      { role: 'user' as const, content: 'Reply with the name Merve as JSON.' },
    ]
    const response_format = {
      type: 'json_schema' as const,
      json_schema: {
        schema: {
          type: 'object',
          properties: { name: { type: 'string' } },
          required: ['name'],
        },
        strict: true,
      },
    }
    const sampling = { temperature: 0, seed: 0, n_predict: 32 }

    // Thinking disabled: the template closes the thinking block in the
    // generation prompt, which the grammar has to accept as well
    for (const enable_thinking of [true, false]) {
      const chat = model.getFormattedChat(messages, undefined, {
        response_format,
        enable_thinking,
      }) as JinjaFormattedChatResult
      expect(chat.grammar).not.toBe('')
      expect(chat.grammar_from_chat_template).toBe(true)

      // A formatted chat can be passed on to a completion as it is
      const formatted = await model.completion({
        ...sampling,
        prompt: chat.prompt,
        grammar: chat.grammar,
        grammar_from_chat_template: chat.grammar_from_chat_template,
        generation_prompt: chat.generation_prompt,
        chat_format: chat.chat_format,
        chat_parser: chat.chat_parser,
      })
      expect(formatted.text).not.toContain('<|im_start|>')
      expect(typeof JSON.parse(formatted.content ?? '').name).toBe('string')

      const result = await model.completion({
        ...sampling,
        messages,
        response_format,
        enable_thinking,
      })
      expect(result.text).not.toContain('<|im_start|>')
      expect(typeof JSON.parse(result.content ?? '').name).toBe('string')
    }

    expect(
      (model.getFormattedChat(messages) as JinjaFormattedChatResult)
        .grammar_from_chat_template,
    ).toBe(false)
  } finally {
    await model.release()
  }
}, 60000)

test('completion with tools', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './Qwen3-0.6B-Q6_K.gguf'),
    vocab_only: true,
  })
  const formattedChat = model.getFormattedChat(
    [
      {
        role: 'user',
        content: 'What is the sum of 1 and 2?',
      },
    ],
    undefined,
    {
      tools: [
        {
          type: 'function',
          function: {
            name: 'calc',
            description: 'Calculates the result of a math expression.',
            parameters: {
              type: 'object',
              properties: {
                expression: {
                  type: 'string',
                  description: 'The math expression to evaluate.',
                },
              },
            },
          },
        },
      ],
    },
  ) as JinjaFormattedChatResult
  expect(JSON.parse(formattedChat.chat_parser)).toEqual(
    expect.objectContaining({
      root: expect.any(Number),
      rules: expect.objectContaining({
        // tool rules are named by index (llama.cpp #30088)
        'tool-0': expect.any(Number),
        'tool-call': expect.any(Number),
        'tool-calls': expect.any(Number),
      }),
    }),
  )
  expect(formattedChat.grammar).toContain('tool-call ::=')
  expect(formattedChat).toMatchSnapshot({
    chat_parser: expect.any(String),
    grammar: expect.any(String),
  })
  await model.release()
})

test('formats FunctionGemma tool calls', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './Qwen3-0.6B-Q6_K.gguf'),
    vocab_only: true,
  })
  try {
    // Minimal template that selects the specialized FunctionGemma parser.
    const template =
      '{# <start_function_call>call:name{}<end_function_call> #}' +
      '{% for message in messages %}<start_of_turn>{{ message.role }}\n' +
      '{{ message.content }}<end_of_turn>\n{% endfor %}' +
      '{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}'
    const chat = model.getFormattedChat(
      [{ role: 'user', content: 'What time is it?' }],
      template,
      {
        tool_choice: 'required',
        tools: [
          {
            type: 'function',
            function: {
              name: 'get_time',
              description: 'Returns the current time.',
              parameters: { type: 'object', properties: {} },
            },
          },
        ],
      },
    ) as JinjaFormattedChatResult
    // tool rules are named by index (llama.cpp #30088)
    expect(chat.grammar).toContain('tool-0 ::=')
    expect(chat.grammar).toContain('"get_time"')
    expect(JSON.parse(chat.chat_parser).rules).toEqual(
      expect.objectContaining({ 'tool-0': expect.any(Number) }),
    )
    expect(chat.preserved_tokens).toContain('<start_function_call>')
  } finally {
    await model.release()
  }
})

test('completion treats an omitted tool_choice as auto', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
    n_ctx: 1024,
    n_gpu_layers: 0,
  })
  try {
    const options = {
      // Minimal template that selects the specialized FunctionGemma parser.
      chat_template:
        '{# <start_function_call>call:name{}<end_function_call> #}' +
        '{% for message in messages %}{{ message.role }}: ' +
        '{{ message.content }}\n{% endfor %}',
      messages: [{ role: 'user', content: 'What time is it?' }],
      tools: [
        {
          type: 'function' as const,
          function: {
            name: 'get_time',
            description: 'Returns the current time.',
            parameters: { type: 'object', properties: {} },
          },
        },
      ],
      n_predict: 1,
      temperature: 0,
    }
    const promptTokens = async (tool_choice?: string) => {
      await model.clearCache()
      const result = await model.completion({ ...options, tool_choice })
      return result.timings.prompt_n
    }
    const auto = await promptTokens('auto')
    // llama.cpp tells the model that tools are disabled when it is 'none'
    expect(await promptTokens('none')).toBeGreaterThan(auto)
    expect(await promptTokens()).toBe(auto)

    await model.parallel.enable({ n_parallel: 1 })
    const { promise } = await model.parallel.completion(options)
    expect((await promise).timings.prompt_n).toBe(auto)
  } finally {
    await model.release()
  }
})

test('completion accepts thinking budget params', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
    n_gpu_layers: 0,
  })
  const result = await model.completion({
    prompt: 'Hello',
    n_predict: 1,
    seed: 0,
    temperature: 0,
    thinking_budget_tokens: 0,
    thinking_start_tag: '<think>',
    thinking_end_tag: '</think>',
  })
  expect(result.text).toEqual(expect.any(String))
  await model.release()
})

test('works fine with vocab_only', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
    vocab_only: true,
  })
  expect(model.getModelInfo()).toMatchSnapshot('model info')
  expect(await model.tokenize('Once upon a time')).toMatchSnapshot('tokenize')
  expect(
    await model.completion({ prompt: 'Once upon a time' }),
  ).toMatchSnapshot('empty result')
  await model.release()
})

test('tokeneize & detokenize & getFormattedChat', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
  })
  {
    const result = await model.tokenize('Once upon a time')
    expect(result).toMatchSnapshot()
  }
  {
    const result = await model.detokenize([123, 123, 123])
    expect(result).toMatchSnapshot()
  }
  {
    const result = model.getFormattedChat([
      { role: 'user', content: 'Hello' },
      { role: 'bot', content: 'Hi' },
    ])
    expect(result).toMatchSnapshot()
  }
  {
    const result = model.getFormattedChat(
      [
        { role: 'user', content: 'Hello' },
        { role: 'bot', content: 'Hi' },
      ],
      '',
      {
        tools: [
          {
            type: 'function',
            function: {
              name: 'ipython',
              description:
                'Runs code in an ipython interpreter and returns the result of the execution after 60 seconds.',
              parameters: {
                type: 'object',
                properties: {
                  code: {
                    type: 'string',
                    description: 'The code to run in the ipython interpreter.',
                  },
                },
                required: ['code'],
              },
            },
          },
        ],
        tool_choice: 'auto',
      },
    )
    expect(result).toMatchSnapshot()
  }
  await model.release()
})

test('embedding', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './bge-small-en.gguf'),
    embedding: true,
    n_gpu_layers: 0,
  })
  const result = await model.embedding('Once upon a time')
  expect(result.embedding.length).toBe(384)
  await model.release()
})

test('devices parameter', async () => {
  // First, get available devices
  const devices = await getBackendDevicesInfo()
  console.log('Available devices:', devices)

  expect(devices).toBeInstanceOf(Array)
  expect(devices.length).toBeGreaterThan(0)

  // Try to load a model with specific devices
  const deviceNames = devices.map((d: any) => d.deviceName)
  console.log('Device names:', deviceNames)

  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
    n_ctx: 512,
    n_gpu_layers: 0, // CPU only for this test
    devices: deviceNames, // Use all available devices
  })

  const info = model.getModelInfo()
  expect(info).toBeDefined()

  // Check used devices
  const usedDevices = model.getUsedDevices()
  console.log('Used devices:', usedDevices)
  expect(Array.isArray(usedDevices)).toBe(true)
  expect(usedDevices.length).toBeGreaterThan(0)
  // Verify that used devices are a subset of requested devices
  usedDevices.forEach((device: string) => {
    expect(deviceNames).toContain(device)
  })

  await model.release()
})

test('loadModelInfo', async () => {
  const result = await loadLlamaModelInfo(
    path.resolve(__dirname, './tiny-random-llama.gguf'),
  )
  expect(result).toMatchSnapshot()
})

test('toggleNativeLog', async () => {
  const logs: string[] = []
  await toggleNativeLog(true)
  const listener = addNativeLogListener((level, text) => {
    logs.push(`${level}: ${text}`)
  })
  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
    n_gpu_layers: 0,
  })
  await model.release()
  await new Promise((resolve) => setTimeout(resolve, 10))
  listener.remove()
  expect(logs.length > 10).toBe(true)
  await toggleNativeLog(false)
})

test('ctx_shift and context_full', async () => {
  // Load model with ctx_shift disabled to test context_full flag
  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
    n_ctx: 20, // Small context size to easily trigger context_full
    ctx_shift: false, // Disable context shifting
  })

  // Generate a completion that should fill the context
  const result1 = await model.completion({
    prompt:
      'Testing context full with a fairly long prompt to ensure we trigger the context_full flag',
    n_predict: 100, // Try to generate a lot of tokens
  })

  // The context_full flag should be set to true
  expect(result1.context_full).toBe(true)
  expect(result1.truncated).toBe(false)

  // Now test with ctx_shift enabled
  const model2 = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
    n_ctx: 20, // Small context size
    ctx_shift: true, // Enable context shifting
  })

  // Generate a completion that should use context shifting
  const result2 = await model2.completion({
    prompt:
      'Testing context shifting with a fairly long prompt that should continue generating',
    n_predict: 20, // Try to generate a lot of tokens
  })

  // The context_full flag should be false since context shifting is enabled
  expect(result2.context_full).toBe(false)
  // The truncated flag should be true because context was shifted
  expect(result2.truncated).toBe(true)

  // Clean up
  await model.release()
  await model2.release()
})

test('completion with n_probs parameter', async () => {
  let streamingTokensWithProbs: any[] = []
  let streamingTokensWithoutProbs: any[] = []

  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
  })

  // Test with n_probs enabled
  const resultWithProbs = await model.completion(
    {
      prompt: 'My name is Merve and my favorite',
      temperature: 0,
      n_predict: 5,
      seed: 0,
      n_probs: 3, // Request top 3 token probabilities
    },
    (data) => {
      expect(data).toMatchObject({ token: expect.any(String) })
      streamingTokensWithProbs.push(data)

      if (data.completion_probabilities) {
        // Verify structure of completion_probabilities in streaming
        expect(Array.isArray(data.completion_probabilities)).toBe(true)
        data.completion_probabilities.forEach((prob: any) => {
          expect(prob).toHaveProperty('content')
          expect(typeof prob.content).toBe('string')
          expect(Array.isArray(prob.probs)).toBe(true)
          expect(prob.probs.length).toBeLessThanOrEqual(3) // Should have at most 3 probabilities
          prob.probs.forEach((p: any) => {
            expect(p).toHaveProperty('tok_str')
            expect(p).toHaveProperty('prob')
            expect(typeof p.tok_str).toBe('string')
            expect(typeof p.prob).toBe('number')
            expect(p.prob).toBeGreaterThanOrEqual(0)
            expect(p.prob).toBeLessThanOrEqual(1)
          })
        })
      }
    },
  )

  // Test without n_probs (default behavior)
  const resultWithoutProbs = await model.completion(
    {
      prompt: 'My name is Merve and my favorite',
      temperature: 0,
      n_predict: 5,
      seed: 0,
      // n_probs: 0 (default)
    },
    (data) => {
      expect(data).toMatchObject({ token: expect.any(String) })
      streamingTokensWithoutProbs.push(data)
    },
  )

  // Verify final result with n_probs has completion_probabilities
  expect(resultWithProbs.completion_probabilities).toBeDefined()
  expect(Array.isArray(resultWithProbs.completion_probabilities)).toBe(true)
  expect(resultWithProbs.completion_probabilities!.length).toBeGreaterThan(0)

  // Verify structure of final completion_probabilities
  resultWithProbs.completion_probabilities!.forEach((prob: any) => {
    expect(prob).toHaveProperty('content')
    expect(typeof prob.content).toBe('string')
    expect(Array.isArray(prob.probs)).toBe(true)
    expect(prob.probs.length).toBeLessThanOrEqual(3) // Should have at most 3 probabilities
    prob.probs.forEach((p: any) => {
      expect(p).toHaveProperty('tok_str')
      expect(p).toHaveProperty('prob')
      expect(typeof p.tok_str).toBe('string')
      expect(typeof p.prob).toBe('number')
      expect(p.prob).toBeGreaterThanOrEqual(0)
      expect(p.prob).toBeLessThanOrEqual(1)
    })
  })

  // Verify final result without n_probs does NOT have completion_probabilities
  expect(resultWithoutProbs.completion_probabilities).toBeUndefined()

  // Verify streaming tokens with n_probs have completion_probabilities when available
  const streamingWithProbs = streamingTokensWithProbs.filter(
    (token) => token.completion_probabilities,
  )
  expect(streamingWithProbs.length).toBeGreaterThan(0)

  // Verify streaming tokens without n_probs do NOT have completion_probabilities
  const streamingWithoutProbs = streamingTokensWithoutProbs.filter(
    (token) => token.completion_probabilities,
  )
  expect(streamingWithoutProbs.length).toBe(0)

  // Test with different n_probs values
  const resultWith1Prob = await model.completion({
    prompt: 'Test',
    temperature: 0,
    n_predict: 2,
    seed: 0,
    n_probs: 1, // Request only top 1 probability
  })

  // Just verify that probabilities are returned when n_probs is set
  if (
    resultWith1Prob.completion_probabilities &&
    resultWith1Prob.completion_probabilities.length > 0
  ) {
    expect(resultWith1Prob.completion_probabilities.length).toBeGreaterThan(0)
  }

  const resultWith10Probs = await model.completion({
    prompt: 'Test',
    temperature: 0,
    n_predict: 2,
    seed: 0,
    n_probs: 10, // Request top 10 probabilities
  })

  // Verify probabilities are returned and structure is correct
  if (
    resultWith10Probs.completion_probabilities &&
    resultWith10Probs.completion_probabilities.length > 0
  ) {
    expect(resultWith10Probs.completion_probabilities.length).toBeGreaterThan(0)
    resultWith10Probs.completion_probabilities.forEach((prob: any) => {
      expect(Array.isArray(prob.probs)).toBe(true)
      expect(prob.probs.length).toBeGreaterThan(0)
    })
  }

  await model.release()
})

test('getBackendDevicesInfo', async () => {
  // Get backend device information
  const devices = await getBackendDevicesInfo()

  console.log('Backend Devices Info:', JSON.stringify(devices, null, 2))

  // Should return an array
  expect(Array.isArray(devices)).toBe(true)
  expect(devices.length).toBeGreaterThan(0)

  // Each device should have the required properties
  devices.forEach((device) => {
    expect(device).toHaveProperty('backend')
    expect(device).toHaveProperty('type')
    expect(device).toHaveProperty('deviceName')
    expect(device).toHaveProperty('maxMemorySize')

    // Type checks
    expect(typeof device.backend).toBe('string')
    expect(typeof device.type).toBe('string')
    expect(typeof device.deviceName).toBe('string')
    expect(typeof device.maxMemorySize).toBe('number')

    // Type should be one of the known values
    expect(['cpu', 'gpu', 'igpu', 'accel', 'unknown']).toContain(device.type)

    // Memory size should be non-negative
    expect(device.maxMemorySize).toBeGreaterThanOrEqual(0)

    // Metadata is optional but should be an object if present
    if (device.metadata) {
      expect(typeof device.metadata).toBe('object')
    }
  })

  // Verify we have at least a CPU backend
  const cpuDevice = devices.find((d) => d.type === 'cpu')
  expect(cpuDevice).toBeDefined()
  expect(cpuDevice?.backend).toBe('CPU')

  // On macOS with Metal support, we should have a Metal GPU device
  if (process.platform === 'darwin') {
    const metalDevice = devices.find((d) => d.backend === 'Metal')
    if (metalDevice) {
      expect(metalDevice.type).toBe('gpu')
      expect(metalDevice.maxMemorySize).toBeGreaterThan(0)

      // Metal devices should have metadata with specific properties
      if (metalDevice.metadata) {
        expect(metalDevice.metadata).toHaveProperty('hasUnifiedMemory')
        expect(typeof metalDevice.metadata.hasUnifiedMemory).toBe('boolean')
      }
    }
  }
})

test('clearCache', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
  })

  // Run first completion to populate the cache
  const result1 = await model.completion({
    prompt: 'Hello, my name is',
    temperature: 0,
    n_predict: 5,
    seed: 0,
  })
  expect(result1.tokens_predicted).toBeGreaterThan(0)

  // Clear cache without clearing data (default)
  model.clearCache()

  // Run second completion - should work fine after cache clear
  const result2 = await model.completion({
    prompt: 'The weather today is',
    temperature: 0,
    n_predict: 5,
    seed: 0,
  })
  expect(result2.tokens_predicted).toBeGreaterThan(0)

  // Clear cache with clearData = true
  model.clearCache(true)

  // Run third completion - should still work fine
  const result3 = await model.completion({
    prompt: 'Once upon a time',
    temperature: 0,
    n_predict: 5,
    seed: 0,
  })
  expect(result3.tokens_predicted).toBeGreaterThan(0)

  await model.release()
})

test('dynamic temperature changes the candidate probabilities', async () => {
  const model = await loadModel({
    model: path.resolve(__dirname, './tiny-random-llama.gguf'),
    n_gpu_layers: 0,
  })
  try {
    const topProb = async (params: {
      dynatemp_range?: number
      dynatemp_exponent?: number
    }) => {
      const result = await model.completion({
        prompt: 'Once upon a time',
        temperature: 1,
        top_k: 4,
        n_predict: 1,
        n_probs: 4,
        seed: 0,
        ...params,
      })
      return result.completion_probabilities![0]!.probs[0]!.prob
    }
    const plain = await topProb({})
    const dynamic = await topProb({ dynatemp_range: 0.9 })
    expect(dynamic).not.toBe(plain)
    expect(
      await topProb({ dynatemp_range: 0.9, dynatemp_exponent: 8 }),
    ).not.toBe(dynamic)
    // Read per request: leaving it out turns it off again
    expect(await topProb({})).toBe(plain)
  } finally {
    await model.release()
  }
})
