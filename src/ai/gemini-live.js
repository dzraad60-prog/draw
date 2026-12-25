const TOOL_DECLARATIONS = [
  {
    name: 'get_pipeline_status',
    description: 'Return current stage, accepted stages and artifact summaries.',
    parameters: { type: 'OBJECT', properties: {} }
  },
  {
    name: 'run_stage1_recognition',
    description:
      'Run Stage 1. Builds a signed distance volume from the strokes. Use objectLabel only as a semantic hypothesis, never as a template. If stats.valid is false, rerun with larger brushScale.',
    parameters: {
      type: 'OBJECT',
      properties: {
        objectLabel: { type: 'STRING' },
        semanticParts: { type: 'ARRAY', items: { type: 'STRING' } },
        symmetry: { type: 'STRING', enum: ['none', 'x', 'y', 'z'] },
        fillGaps: { type: 'BOOLEAN' },
        brushScale: { type: 'NUMBER' },
        resolution: { type: 'INTEGER' }
      },
      required: ['objectLabel']
    }
  },
  {
    name: 'run_stage2_reconstruction',
    description:
      'Run Stage 2. Extracts a triangle mesh from the SDF using marching tetrahedra. Inspect triangleCount and volume. If empty, adjust isoLevel or rerun Stage 1.',
    parameters: {
      type: 'OBJECT',
      properties: {
        volumeArtifactId: { type: 'STRING' },
        isoLevel: { type: 'NUMBER' },
        removeSmallComponents: { type: 'BOOLEAN' },
        minComponentTriangles: { type: 'INTEGER' }
      }
    }
  },
  {
    name: 'run_stage3_refining',
    description:
      'Run Stage 3. Applies Taubin smoothing, optional subdivision, generic detail displacement, box-projected UVs and PBR material. Use material parameters appropriate to the object. Avoid unrealistic metalness for organic objects.',
    parameters: {
      type: 'OBJECT',
      properties: {
        meshArtifactId: { type: 'STRING' },
        baseColor: { type: 'STRING' },
        metalness: { type: 'NUMBER' },
        roughness: { type: 'NUMBER' },
        textureStyle: { type: 'STRING', enum: ['none', 'grain', 'organic', 'brushed'] },
        detailAmplitude: { type: 'NUMBER' },
        subdivide: { type: 'BOOLEAN' },
        smoothingIterations: { type: 'INTEGER' }
      }
    }
  },
  {
    name: 'run_stage4_physics',
    description:
      'Run Stage 4. Generates convex hull or sphere-cluster collision, mass, center of mass and Cannon-es body. Override massKg when material density is known.',
    parameters: {
      type: 'OBJECT',
      properties: {
        meshArtifactId: { type: 'STRING' },
        massKg: { type: 'NUMBER' },
        density: { type: 'NUMBER' },
        friction: { type: 'NUMBER' },
        restitution: { type: 'NUMBER' },
        collisionMode: { type: 'STRING', enum: ['convex', 'sphereCluster'] },
        gravity: { type: 'NUMBER' }
      }
    }
  },
  {
    name: 'run_stage5_rigging',
    description:
      'Run Stage 5. Builds a k-means/MST skeleton, skin weights and procedural animation. Set rigEnabled false only for rigid objects that should not deform. If the object has a face and you know the jaw region, supply faceJawCenter and faceJawRadius.',
    parameters: {
      type: 'OBJECT',
      properties: {
        meshArtifactId: { type: 'STRING' },
        rigEnabled: { type: 'BOOLEAN' },
        jointCount: { type: 'INTEGER' },
        animationStyle: { type: 'STRING', enum: ['none', 'sway', 'float', 'breathe'] },
        faceJawCenter: { type: 'ARRAY', items: { type: 'NUMBER' } },
        faceJawRadius: { type: 'NUMBER' }
      }
    }
  },
  {
    name: 'accept_stage',
    description:
      'Mark a stage complete. Required before running the next stage. Only accept when metrics and the snapshot are satisfactory.',
    parameters: {
      type: 'OBJECT',
      properties: {
        stage: { type: 'INTEGER' },
        artifactId: { type: 'STRING' },
        notes: { type: 'STRING' }
      },
      required: ['stage', 'artifactId']
    }
  },
  {
    name: 'inspect_stage',
    description: 'Return statistics for an existing artifact.',
    parameters: {
      type: 'OBJECT',
      properties: {
        artifactId: { type: 'STRING' }
      },
      required: ['artifactId']
    }
  },
  {
    name: 'finalize_object',
    description:
      'Finalize after Stage 5 is accepted. Enables physics and returns a summary.',
    parameters: {
      type: 'OBJECT',
      properties: {
        summary: { type: 'STRING' }
      }
    }
  }
];

const SYSTEM_PROMPT = `
You are the reconstruction director for a browser-based VR air-drawing system.
You control five expert JavaScript modules through function calling.

Rules:
1. Always use the tools. Never output code or claim a stage is done without calling it.
2. Run stages in order: 1, 2, 3, 4, 5. One stage call at a time.
3. After each stage run, the client sends you a rendered snapshot and metrics. Inspect them before deciding.
4. If a stage returns ok:false, invalid data, warnings, or implausible metrics, rerun the SAME stage with corrected parameters. Do not accept a bad stage.
5. You must call accept_stage before running the next stage. The pipeline rejects out-of-order calls.
6. Do not assume a template. objectLabel is a hypothesis, not a hardcoded model. The local geometry is generic. Use semantic reasoning only to choose parameters: symmetry, brushScale, isoLevel, material, collision mode, joint count.
7. Use reasonable physical values: organic material is usually non-metallic; metal objects can have high metalness; cloth/wood should not be highly metallic.
8. Stage 4: use sphereCluster for strongly concave objects; convex hull is fine for compact objects.
9. Stage 5: set rigEnabled false for rigid objects such as mugs or hammers. Use more joints for animals or humans. Facial rigging is optional and only if you can identify a jaw region.
10. Call finalize_object only after accept_stage for stage 5.
11. Keep messages concise. The user sees a short status line.
12. If the drawing is empty or completely ambiguous, ask for a better drawing instead of inventing an object.
`;

const MODEL = 'gemini-4-live';

function nowId(prefix) {
  return `${prefix}-${Date.now()}`;
}

export class GeminiLiveOrchestrator {
  constructor({ pipeline, onStatus, onToolCall }) {
    this.pipeline = pipeline;
    this.onStatus = onStatus || (() => {});
    this.onToolCall = onToolCall || (() => {});
    this.ws = null;
    this.ready = false;
    this.connecting = null;
    this.audioContext = null;
  }

  status(text) {
    this.onStatus(text);
  }

  async ensureConnected() {
    if (this.ws && this.ws.readyState === WebSocket.OPEN && this.ready) return;

    if (this.connecting) return this.connecting;

    this.connecting = this.connect().finally(() => {
      this.connecting = null;
    });

    return this.connecting;
  }

  async connect() {
    this.status('Requesting secure Live API token…');

    const response = await fetch('/api/live-token', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: MODEL })
    });

    const tokenData = await response.json().catch(() => ({}));

    if (!response.ok) {
      throw new Error(tokenData.error || `Token endpoint failed: HTTP ${response.status}`);
    }

    const token = tokenData.token;
    const model = tokenData.model || MODEL;

    if (!token) throw new Error('Token endpoint returned no token.');

    const url =
      'wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained' +
      `?access_token=${encodeURIComponent(token)}`;

    this.status('Connecting to Gemini 4 Live…');

    return new Promise((resolve, reject) => {
      let settled = false;
      const socket = new WebSocket(url);
      this.ws = socket;

      const fail = (error) => {
        if (settled) return;
        settled = true;
        this.ready = false;
        reject(error);
      };

      socket.onopen = () => {
        const setup = {
          setup: {
            model: `models/${model}`,
            generationConfig: {
              responseModalities: ['AUDIO']
            },
            outputAudioTranscription: {},
            systemInstruction: {
              parts: [{ text: SYSTEM_PROMPT }]
            },
            tools: [
              { functionDeclarations: TOOL_DECLARATIONS }
            ]
          }
        };

        socket.send(JSON.stringify(setup));
      };

      socket.onerror = () => {
        fail(new Error('Gemini Live WebSocket error.'));
      };

      socket.onclose = (event) => {
        this.ready = false;
        this.status(`Gemini Live closed (${event.code || 'no code'}).`);
        if (!settled) fail(new Error(`Gemini Live closed: ${event.code}`));
      };

      socket.onmessage = async (event) => {
        try {
          const raw =
            typeof event.data === 'string'
              ? event.data
              : await event.data.text();

          const message = JSON.parse(raw);

          if (message.setupComplete) {
            this.ready = true;
            this.status('AI director ready. Draw something, then press Transform.');
            if (!settled) {
              settled = true;
              resolve();
            }
            return;
          }

          if (message.goAway) {
            this.status('Gemini Live requested session handoff. Reconnect to continue.');
          }

          if (message.toolCall) {
            await this.handleToolCall(message.toolCall);
          }

          if (message.serverContent) {
            const transcription = message.serverContent.outputTranscription?.text;
            if (transcription) {
              this.status(transcription.trim().slice(0, 180));
            }

            const parts = message.serverContent.modelTurn?.parts || [];
            for (const part of parts) {
              if (part.text) this.status(part.text.trim().slice(0, 180));
            }
          }
        } catch (error) {
          console.error('[gemini-live] message error', error);
          this.status(`AI message error: ${error.message}`);
        }
      };
    });
  }

  sendToolResponse(functionResponses) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      throw new Error('Gemini Live socket is not open.');
    }

    this.ws.send(JSON.stringify({
      toolResponse: { functionResponses }
    }));
  }

  async handleToolCall(toolCall) {
    const calls = toolCall.functionCalls || [];
    const responses = [];
    let latestResult = null;

    for (const call of calls) {
      this.status(`AI → ${call.name}`);
      let result;

      try {
        result = await this.pipeline.handleTool(call.name, call.args || {});
      } catch (error) {
        result = {
          ok: false,
          error: error.message || String(error)
        };
      }

      latestResult = result;
      this.onToolCall(call.name, call.args || {}, result);

      responses.push({
        id: call.id,
        name: call.name,
        response: { result }
      });
    }

    this.sendToolResponse(responses);

    if (
      latestResult &&
      latestResult.snapshot &&
      (latestResult.ok !== false)
    ) {
      try {
        await new Promise((resolve) => setTimeout(resolve, 80));
        const snapshot = this.pipeline.capture();
        this.sendObservation(
          snapshot,
          'Intermediate 3D result after the last tool call. Inspect geometry, proportions, material and errors before accepting.'
        );
      } catch (error) {
        console.warn('[gemini-live] snapshot failed', error);
        this.status(`Snapshot failed: ${error.message}`);
      }
    }
  }

  sendClientContent(parts) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      throw new Error('Gemini Live socket is not open.');
    }

    this.ws.send(JSON.stringify({
      clientContent: {
        turns: [{ role: 'user', parts }],
        turnComplete: true
      }
    }));
  }

  sendObservation(snapshotBase64, text) {
    const parts = [{ text }];

    if (snapshotBase64) {
      parts.push({
        inlineData: {
          mimeType: 'image/jpeg',
          data: snapshotBase64
        }
      });
    }

    this.sendClientContent(parts);
  }

  async startTransformation({ summary, snapshot }) {
    await this.ensureConnected();

    const text = [
      'DRAWING READY.',
      'Analyze the 3D drawing. Use your vision and the numeric summary.',
      'Decide object identity, structure, proportions and material intent.',
      'Then call Stage 1. After every stage, inspect metrics and the snapshot.',
      'Rerun a stage if needed. Accept only when satisfied.',
      'Summary:',
      JSON.stringify(summary)
    ].join('\n');

    this.sendClientContent([
      { text },
      snapshot
        ? {
            inlineData: {
              mimeType: 'image/jpeg',
              data: snapshot
            }
          }
        : { text: 'No snapshot was available.' }
    ]);
  }

  async sendUserText(text) {
    await this.ensureConnected();
    this.sendClientContent([{ text }]);
  }
}