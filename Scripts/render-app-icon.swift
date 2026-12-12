// Generate the Finder and Dock icon from the same shape at each pixel size.
import AppKit

let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
let rgb = CGColorSpace(name: CGColorSpace.sRGB)!
let gradient = CGGradient(colorsSpace: rgb, colors: [
    CGColor(srgbRed: 0.21, green: 0.65, blue: 1.00, alpha: 1),
    CGColor(srgbRed: 0.15, green: 0.43, blue: 0.95, alpha: 1),
    CGColor(srgbRed: 0.27, green: 0.22, blue: 0.80, alpha: 1)
] as CFArray, locations: [0, 0.52, 1])!

for side in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let pixels = side * scale
        let context = CGContext(data: nil, width: pixels, height: pixels, bitsPerComponent: 8, bytesPerRow: 0,
                                space: rgb, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        let factor = CGFloat(pixels) / 1024
        context.scaleBy(x: factor, y: factor)
        let tile = CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824),
                          cornerWidth: 192, cornerHeight: 192, transform: nil)
        context.saveGState()
        context.setShadow(offset: CGSize(width: 0, height: -12 * factor), blur: 22 * factor,
                          color: CGColor(gray: 0, alpha: 0.28))
        context.addPath(tile)
        context.fillPath()
        context.restoreGState()
        context.addPath(tile)
        context.clip()
        context.drawLinearGradient(gradient, start: CGPoint(x: 100, y: 924), end: CGPoint(x: 924, y: 100), options: [])
        context.setStrokeColor(CGColor(gray: 1, alpha: 0.35))
        context.setLineWidth(9)
        context.addPath(tile)
        context.strokePath()
        context.setLineCap(.round)
        context.setLineJoin(.round)
        context.setLineWidth(pixels <= 32 ? 65 : 57)
        context.setStrokeColor(CGColor(gray: 1, alpha: 1))
        context.setShadow(offset: CGSize(width: 0, height: -8 * factor), blur: 10 * factor,
                          color: CGColor(gray: 0, alpha: 0.17))
        context.addLines(between: [.init(x: 364, y: 640), .init(x: 225, y: 512), .init(x: 364, y: 384)])
        context.addLines(between: [.init(x: 660, y: 640), .init(x: 799, y: 512), .init(x: 660, y: 384)])
        context.addLines(between: [.init(x: 449, y: 302), .init(x: 575, y: 722)])
        context.strokePath()
        let bitmap = NSBitmapImageRep(cgImage: context.makeImage()!)
        let name = "icon_\(side)x\(side)" + (scale == 2 ? "@2x" : "") + ".png"
        try bitmap.representation(using: .png, properties: [:])!.write(to: directory.appendingPathComponent(name))
    }
}
