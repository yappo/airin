"""Build standalone module copies so extensions can use private engine state.

Require the expected layout. An upstream refactor must fail at build time
instead of silently disabling part of the experiment.
"""
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parents[1]
engine = root / "Sources/QwenEngine"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Update M4Joint for this version of QwenEngine near {old!r}")
    return text.replace(old, new)


def append(text, source, extra):
    (out / source).write_text(text + "\n" + (here / extra).read_text())


# One queue and one shared arena. The two-token projection uses one
# threadgroup per row. Keep the existing kernels for every other shape.
text = (engine / "MetalGraph.swift").read_text()
text = replace(text, 'kernel = tokens == 2 ? "affine_q8_2"',
               'kernel = tokens == 2 ? (cols == 2048 && rows >= 512 ? "sliced_q8_2" : "affine_q8_2")')
text = replace(text, '|| name == "affine_q8_2"', '|| name == "sliced_q8_2" || name == "affine_q8_2"')
text = replace(text, 'if name == "index_select_packed" {', '''if name == "sliced_q8_2" {
            guard params[1] == 2048, params[4] == 2, threads * 16 == params[0] * 256,
                  pipeline.threadExecutionWidth == 32, pipeline.maxTotalThreadsPerThreadgroup >= 256 else {
                throw EngineError("Unsupported two-token projection")
            }
            group = 256
        } else if name == "index_select_packed" {''')
text = replace(text, 'encoder.dispatchThreads(MTLSize(width: threads,',
               'encoder.dispatchThreads(MTLSize(width: name == "sliced_q8_2" ? threads * 16 : threads,')
text = replace(text, '    func finish() throws {',
               '    var intervals = [[Double]]()\n    func finish() throws {')
text = replace(text, 'func begin(verification: Bool = false) throws {',
               'func begin(verification: Bool = false, before: ((MTLCommandBuffer)->Void)?=nil) throws {')
text = replace(text, '''        guard command == nil, let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder(dispatchType: concurrent ? .concurrent : .serial) else {''',
               '''        guard command == nil, let cmd = queue.makeCommandBuffer() else {throw EngineError("No command")}
        before?(cmd)
        guard let enc = cmd.makeComputeCommandEncoder(dispatchType: concurrent ? .concurrent : .serial) else {''')
append(text, "MetalGraph.swift", "Submit.swift")

# The same prefill runs on all 40 layers. Only GPU-owned layers may
# switch to the extended history. CPU layers retain the bound pointers.
text = (engine / "Decoder.swift").read_text()
text = replace(text, "public final class QwenDecoder {",
               "public final class QwenDecoder {\n    var limitGPU = 24")
text = replace(text, "private static let verificationWidth = 8", "private static let verificationWidth = 32")
text = replace(text, "static let updateCapacity = 12", "static let updateCapacity = 40")
text = replace(text, "let expandedLayers = try layers.map { layer -> State in",
               """let expandedLayers = try layers.enumerated().map { (i,layer) -> State in
            guard i < limitGPU else { return layer }""")
for component in ["Pipeline.swift", "Positions.swift"]:
    text += "\n" + (here / component).read_text()
append(text, "Decoder.swift", "Forecast.swift")

text = (engine / "NativeDraft.swift").read_text()
text = replace(text, "  private let model: QwenDecoder", "  private var host = false\n  private let model: QwenDecoder")
text = replace(text, "    try autoreleasepool { try encode(tokens, hidden:hidden, predict:predict) }",
               """    if host { return try runHost(tokens, hidden:hidden, predict:predict) }
    return try autoreleasepool { try encode(tokens, hidden:hidden, predict:predict) }""")
append(text, "NativeDraft.swift", "Proposals.swift")
resources = out / "Resources.bundle"
(resources / "Shaders").mkdir(parents=True, exist_ok=True)
(resources / "Shaders/Qwen.metal").write_text(
    (engine / "Shaders/Qwen.metal").read_text() + "\n" + (here / "Paired.metal").read_text())
(resources / "Head.metal").write_bytes((here / "Head.metal").read_bytes())
(resources / "model-manifest.json").write_bytes((root / "Scripts/model-manifest.json").read_bytes())


def declaration(filename, signature):
    source = (engine / filename).read_text()
    if source.count(signature) != 1:
        raise RuntimeError(f"Update M4Joint support for {signature}")
    begin = source.index(signature)
    return source[begin:source.index("\n}", begin) + 2] + "\n"


(out / "Support.swift").write_text(
    "import Darwin\nimport Foundation\n"
    + declaration("RunMetrics.swift", "public func systemSwapUsedBytes()")
    + declaration("RunMetrics.swift", "struct DraftGPUTime: Encodable {")
    + declaration("ToolPrefix.swift", "extension AttentionState {\n    func promptRegions(")
)
