import AppKit

let folder = URL(fileURLWithPath: CommandLine.arguments[1])
for size in [16,32,128,256,512] {
    for factor in [1,2] {
        let pixels = size * factor
        let image = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: 0, bitsPerPixel: 0)!
        let context = NSGraphicsContext(bitmapImageRep: image)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = context
        let scale = CGFloat(pixels)/1024
        context.cgContext.scaleBy(x:scale,y:scale)
        let background = NSBezierPath(roundedRect: NSRect(x:82,y:82,width:860,height:860),
                                      xRadius:196,yRadius:196)
        NSGradient(starting:NSColor(srgbRed:0.05,green:0.13,blue:0.22,alpha:1),
                   ending:NSColor(srgbRed:0.14,green:0.33,blue:0.41,alpha:1))!
            .draw(in: background, angle: 62)
        for (x,y,c) in [(224,388,NSColor(srgbRed:0.29,green:0.94,blue:0.79,alpha:1)),(388,224,NSColor.white)] {
            let edge = NSBezierPath(roundedRect: NSRect(x:x,y:y,width:412,height:412), xRadius:92,yRadius:92)
            c.setStroke()
            edge.lineWidth = 66
            edge.stroke()
        }
        context.flushGraphics()
        NSGraphicsContext.restoreGraphicsState()
        let suffix = factor == 2 ? "@2x" : ""
        let name = "icon_\(size)x\(size)\(suffix).png"
        try image.representation(using: .png, properties: [:])!.write(to: folder.appendingPathComponent(name))
    }
}
