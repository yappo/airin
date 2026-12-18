extension MetalGraph {
  // Stop encoding without implicitly sending speculative work to the device.
  // Pipeline owns submission, completion, cancellation and the output buffers.
  func flushPart() throws -> MTLCommandBuffer {
    guard let command, let encoder, dispatchOrder == .barriers, submitted.isEmpty else {
      throw EngineError("Unexpected Metal encoder state")
    }
    encoder.endEncoding()
    self.command = nil
    self.encoder = nil
    dispatchOrder = .serial
    return command
  }
}
