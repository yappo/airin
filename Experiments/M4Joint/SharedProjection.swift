import Foundation
import Metal

/// Reuse the CPU's packed int8 activations and rounding order. The GPU
/// takes a suffix of the Q6 vocabulary only when its next group is done.
final class SharedProjection {
  struct Job: Encodable {
    let batch, firstRow: Int
    let gpuStart, gpuEnd, cpuStart, cpuEnd, completed: Double
  }

  private let graph: MetalGraph
  private let inputs, params, output: Slice
  private let weights: [Slice]
  private let pipelines: [MTLComputePipelineState]
  private var command: MTLCommandBuffer?
  private var pending: MTLCommandBuffer?
  private var submitted = 0.0
  private let count = 248320
  private(set) var jobs = [Job]()
  private(set) var failure: Error?

  init(_ graph: MetalGraph) throws {
    self.graph = graph
    inputs = try graph.allocateBytes(4 * 8192)
    params = try graph.allocate(4 * 256)
    output = try graph.allocate(4 * count)
    weights = try ["weight", "scales", "biases"].map {
      try graph.weight("language_model.lm_head." + $0)
    }
    let source = try String(
      contentsOf: rootURL.appendingPathComponent("Resources.bundle/Head.metal"), encoding: .utf8)
    let options = MTLCompileOptions()
    options.mathMode = .safe
    let library = try graph.device.makeLibrary(source: source, options: options)
    pipelines = try [1, 2, 4].map { width in
      guard let function = library.makeFunction(name: "split_head_" + String(width)) else {
        throw EngineError("Missing vocabulary kernel")
      }
      let state = try graph.device.makeComputePipelineState(function: function)
      guard state.threadExecutionWidth == 32, state.maxTotalThreadsPerThreadgroup >= 128 else {
        throw EngineError("Unsupported vocabulary kernel")
      }
      return state
    }
  }

  func attach(_ next: MTLCommandBuffer?) {
    pending = next
    shareHead(
      Unmanaged.passUnretained(self).toOpaque(),
      { context, x, scale, sum, stride, batch in
        let owner = Unmanaged<SharedProjection>.fromOpaque(context!).takeUnretainedValue()
        return Int32(owner.start(x!, scale!, sum!, Int(stride), Int(batch)))
      },
      { context, target, first, batch in
        let owner = Unmanaged<SharedProjection>.fromOpaque(context!).takeUnretainedValue()
        owner.join(target!, Int(first), Int(batch))
      })
  }

  func detach() {
    shareHead(nil, nil, nil)
    pending = nil
  }

  private func start(
    _ x: UnsafeRawPointer, _ scale: UnsafeRawPointer, _ sum: UnsafeRawPointer,
    _ stride: Int, _ batch: Int
  ) -> Int {
    if let pending, pending.status != .completed { return count }
    precondition(command == nil && (1...4).contains(batch))
    guard let cmd = graph.queue.makeCommandBuffer(), let encoder = cmd.makeComputeCommandEncoder()
    else { return count }
    // Round the measured 39% share down to a whole CPU tile.
    let boundary = count - (count / 128 * 39 / 100) * 128
    for i in 0..<batch {
      memcpy(inputs.pointer + i * 8192, x + i * stride, 2048)
      memcpy(params.pointer + i * 1024, scale + i * stride, 128)
      memcpy(params.pointer + i * 1024 + 512, sum + i * stride, 128)
    }
    encoder.setComputePipelineState(pipelines[min(batch - 1, 2)])
    var values = [UInt32(count), 2048, UInt32(boundary), UInt32(batch)]
    for (i, buffer) in weights.enumerated() {
      let offset = buffer.offset % 16
      values.append(UInt32(offset))
      encoder.setBuffer(buffer.buffer, offset: buffer.offset - offset, index: i)
    }
    for (i, buffer) in [inputs, params, output].enumerated() {
      encoder.setBuffer(buffer.buffer, offset: buffer.offset, index: i + 3)
    }
    values.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 6) }
    encoder.dispatchThreads(
      MTLSize(width: 16 * (count - boundary), height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    encoder.endEncoding()
    command = cmd
    cmd.commit()
    submitted = now()
    return boundary
  }

  private func join(_ dest: UnsafeMutableRawPointer, _ start: Int, _ batch: Int) {
    let hostEnd = now()
    let cmd = command!
    defer { command = nil }
    cmd.waitUntilCompleted()
    guard cmd.status == .completed, cmd.gpuStartTime > 0 else {
      failure = cmd.error ?? EngineError("Missing GPU projection")
      return
    }
    jobs.append(
      Job(
        batch: batch, firstRow: start, gpuStart: cmd.gpuStartTime, gpuEnd: cmd.gpuEndTime,
        cpuStart: submitted, cpuEnd: hostEnd, completed: now()))
    for i in 0..<batch {
      memcpy(dest + 4 * (i * count + start), output.pointer + 4 * i * count, 4 * (count - start))
    }
  }
}
