// Run from Assets/Brand/Source with the paths to the rendered chime and output.
import AppKit
import Foundation

let args = CommandLine.arguments
guard args.count == 3,
      let bell = NSImage(contentsOfFile: args[1]),
      let letters = NSImage(contentsOfFile: "wordmark.svg"),
      let font = NSFont(name: "AvenirNext-Medium", size: 15.3)
else {
    fatalError("Expected Logo <airin-symbol.png> <airin-logo.png>, wordmark.svg and Avenir Next Medium")
}

let scale = 4
let width = 626
let height = 214
guard let canvas = CGContext(
    data: nil, width: width * scale, height: height * scale, bitsPerComponent: 8,
    bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
) else { fatalError("Cannot create the logo canvas") }

let graphics = NSGraphicsContext(cgContext: canvas, flipped: false)
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = graphics
canvas.interpolationQuality = .high
canvas.scaleBy(x: CGFloat(scale), y: CGFloat(scale))
canvas.setFillColor(CGColor(gray: 1, alpha: 1))
canvas.fill(CGRect(x: 0, y: 0, width: width, height: height))

// The symbol has the same transparent margins as the icon master.
bell.draw(in: NSRect(x: -42, y: -29, width: 260, height: 260))
letters.draw(in: NSRect(x: 226, y: 64, width: 372, height: 127))
let tagline = NSAttributedString(
    string: "A fast, responsive AI agent optimized for MacBook Air.",
    attributes: [
        .font: font, .kern: 0.035,
        .foregroundColor: NSColor(srgbRed: 0.175, green: 0.276, blue: 0.402, alpha: 1)
    ]
)
tagline.draw(at: NSPoint(x: 410 - tagline.size().width / 2, y: 30))
graphics.flushGraphics()
NSGraphicsContext.restoreGraphicsState()

guard let image = canvas.makeImage(),
      let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
else { fatalError("Cannot encode the logo") }
try png.write(to: URL(fileURLWithPath: args[2]), options: .atomic)
