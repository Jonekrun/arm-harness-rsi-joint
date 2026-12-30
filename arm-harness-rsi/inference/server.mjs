import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { createServer } from "node:http";
import { resolve } from "node:path";
import { getLlama, LlamaGrammarEvaluationState } from "node-llama-cpp";

const [, , file, device = "vulkan", port = "18312"] = process.argv;
if (!file) throw new Error("Usage: node server.mjs <model.gguf> [vulkan|cpu|cuda] [port]");
const hash = createHash("sha256");
for await (const chunk of createReadStream(resolve(file))) hash.update(chunk);
const weight_sha256 = hash.digest("hex");
const llama = await getLlama({
    gpu: device === "cpu" ? false : device,
    build: "never",
    logLevel: "error"
});
const model = await llama.loadModel({ modelPath: resolve(file) });
const context = await model.createContext({ contextSize: 4096, sequences: 1 });
const sequence = context.getSequence();
const grammars = new Map();
let pending = Promise.resolve();

async function complete(request) {
    const { prompt, grammar, n_predict = 1, temperature = 0 } = request;
    if (typeof prompt !== "string" || !grammar || !Number.isInteger(n_predict) || n_predict < 1 || n_predict > 96 || temperature !== 0)
        throw new Error("Expected a raw ChatML prompt, a grammar, and 1 to 96 greedy tokens");
    if (!grammars.has(grammar))
        grammars.set(grammar, await llama.createGrammar({ grammar }));
    const tokens = model.tokenize(prompt, true);
    if (tokens.length === 0 || tokens.length >= context.contextSize)
        throw new Error("Prompt does not fit the context");
    await sequence.adaptStateToTokens(tokens.slice(0, -1), false);
    const options = {
        temperature: 0,
        seed: 42,
        grammarEvaluationState: new LlamaGrammarEvaluationState({ model, grammar: grammars.get(grammar) })
    };
    const generated = [];
    for await (const token of sequence.evaluate(tokens.slice(sequence.nextTokenIndex), options)) {
        if (model.isEogToken(token)) break;
        generated.push(token);
        if (generated.length === n_predict) break;
    }
    return { content: model.detokenize(generated), tokens_predicted: generated.length };
}

const details = { weight_sha256, backend: "node-llama-cpp 3.22.5", gpu: llama.gpu, gpuLayers: model.gpuLayers };
const server = createServer(async (req, res) => {
    res.setHeader("content-type", "application/json");
    try {
        if (req.method === "GET" && req.url === "/health")
            return res.end(JSON.stringify({ status: "ok", ...details }));
        if (req.method !== "POST" || req.url !== "/completion") {
            res.statusCode = 404;
            return res.end(JSON.stringify({ error: "Unknown endpoint" }));
        }
        const chunks = [];
        let size = 0;
        for await (const chunk of req) {
            size += chunk.length;
            if (size > 100000) throw new Error("Request exceeds size limit");
            chunks.push(chunk);
        }
        const request = JSON.parse(Buffer.concat(chunks).toString("utf8"));
        const job = pending.then(() => complete(request));
        pending = job.catch(() => {});
        res.end(JSON.stringify(await job));
    } catch (error) {
        res.statusCode = 400;
        res.end(JSON.stringify({ error: String(error) }));
    }
});
server.listen(Number(port), "127.0.0.1", () => console.log(JSON.stringify(details)));
