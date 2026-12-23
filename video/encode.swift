// swiftc -O encode.swift -o encode && ./encode FRAMES_DIR FPS SCORE.wav OUT.mp4 : H.264 and AAC with the encoders that macOS has
import AVFoundation
import CoreImage
let a = CommandLine.arguments, fps = Int32(a[2])!, out = URL(fileURLWithPath: a[4]); try? FileManager.default.removeItem(at: out)
let files = try! FileManager.default.contentsOfDirectory(atPath: a[1]).filter { $0.hasSuffix(".jpg") }.sorted().map { URL(fileURLWithPath: a[1] + "/" + $0) }
func image(_ u: URL) -> CGImage { let s = CGImageSourceCreateWithURL(u as CFURL, nil)!; return CGImageSourceCreateImageAtIndex(s, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary)! }
let first = image(files[0]), w = first.width, h = first.height, writer = try! AVAssetWriter(outputURL: out, fileType: .mp4); writer.shouldOptimizeForNetworkUse = true
let colour = [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2, AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2, AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]
let video = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h, AVVideoColorPropertiesKey: colour, AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 9_000_000, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel, AVVideoExpectedSourceFrameRateKey: fps, AVVideoMaxKeyFrameIntervalKey: fps * 2]])
let pix = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: video, sourcePixelBufferAttributes: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h])
let audio = AVAssetWriterInput(mediaType: .audio, outputSettings: [AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2, AVEncoderBitRateKey: 256_000])
writer.add(video); writer.add(audio); precondition(writer.startWriting()); writer.startSession(atSourceTime: .zero)
let asset = AVURLAsset(url: URL(fileURLWithPath: a[3])), gate = DispatchSemaphore(value: 0); var track: AVAssetTrack!
asset.loadTracks(withMediaType: .audio) { t, _ in track = t![0]; gate.signal() }; gate.wait()
let reader = try! AVAssetReader(asset: asset), samples = AVAssetReaderTrackOutput(track: track, outputSettings: [AVFormatIDKey: kAudioFormatLinearPCM]); reader.add(samples); reader.startReading()
let both = DispatchGroup(); both.enter(); both.enter(); var n = 0
audio.requestMediaDataWhenReady(on: DispatchQueue(label: "a")) { while audio.isReadyForMoreMediaData { if let s = samples.copyNextSampleBuffer() { audio.append(s) } else { audio.markAsFinished(); both.leave(); return } } }
let space = CGColorSpace(name: CGColorSpace.itur_709)!
video.requestMediaDataWhenReady(on: DispatchQueue(label: "v")) { while video.isReadyForMoreMediaData {
  if n == files.count { video.markAsFinished(); both.leave(); return }
  autoreleasepool { var b: CVPixelBuffer?; CVPixelBufferPoolCreatePixelBuffer(nil, pix.pixelBufferPool!, &b); CVPixelBufferLockBaseAddress(b!, [])
    // The frames are drawn with their own numbers, so that sRGB colours arrive unchanged.
    let img = image(files[n]).copy(colorSpace: space)!, c = CGContext(data: CVPixelBufferGetBaseAddress(b!), width: w, height: h, bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(b!), space: space, bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
    c.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h)); CVPixelBufferUnlockBaseAddress(b!, []); pix.append(b!, withPresentationTime: CMTime(value: CMTimeValue(n), timescale: fps)); n += 1 } } }
both.wait(); writer.endSession(atSourceTime: CMTime(value: CMTimeValue(files.count), timescale: fps)); writer.finishWriting { gate.signal() }; gate.wait(); print(writer.status == .completed ? "ok" : "\(writer.error!)", n, "frames")
