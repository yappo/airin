/// Each tile contains two adjacent rows of 256 six-bit weights followed by
/// their four pairs of BF16 affine coefficients. Safetensors can start at
/// any byte offset, so all source loads explicitly accept unaligned pointers.
func packVocabulary(weights: UnsafeRawPointer, scales: UnsafeRawPointer, biases: UnsafeRawPointer,
                    into destination: UnsafeMutableRawPointer, rows: Int, columns: Int) {
    precondition(rows.isMultiple(of: 2) && columns.isMultiple(of: 256))
    let tiles = destination.assumingMemoryBound(to: UInt32.self)
    let blocks = columns / 256, rowBytes = columns / 4 * 3
    for pair in 0..<rows / 2 {
        for block in 0..<blocks {
            let tile = tiles + (pair * blocks + block) * 104
            let upper = weights + pair * 2 * rowBytes + block * 192
            let lower = upper + rowBytes
            for lane in 0..<32 {
                let offset = lane * 6
                tile[lane] = upper.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
                let upperTail = upper.loadUnaligned(fromByteOffset: offset + 4, as: UInt16.self)
                let lowerStart = lower.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
                tile[32 + lane] = UInt32(upperTail) | (UInt32(lowerStart) << 16)
                tile[64 + lane] = lower.loadUnaligned(fromByteOffset: offset + 2, as: UInt32.self)
            }
            for group in 0..<4 {
                for row in 0..<2 {
                    let offset = ((pair * 2 + row) * (columns / 64) + block * 4 + group) * 2
                    let scale = scales.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
                    let bias = biases.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
                    tile[96 + group * 2 + row] = UInt32(scale) | (UInt32(bias) << 16)
                }
            }
        }
    }
}
