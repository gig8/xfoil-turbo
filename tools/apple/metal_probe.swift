// Asks the GPU of this Mac whether its single precision arithmetic gives the same bits as the CPU, with fast math off.
import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice() else { print("no Metal device"); exit(0) }
print("device:", device.name, "| shared memory:", device.hasUnifiedMemory)

let source = """
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)
kernel void probe(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float a = as_type<float>(in[3*i]), b = as_type<float>(in[3*i+1]), c = as_type<float>(in[3*i+2]);
    out[8*i+0] = as_type<uint>(a + b);
    out[8*i+1] = as_type<uint>(a - b);
    out[8*i+2] = as_type<uint>(a * b);
    out[8*i+3] = as_type<uint>(a / b);
    out[8*i+4] = as_type<uint>(precise::sqrt(fabs(a)));
    out[8*i+5] = as_type<uint>(fma(a, b, c));
    float p = a * b;
    out[8*i+6] = as_type<uint>(p + c);
    out[8*i+7] = as_type<uint>(a < b ? 1.0f : 0.0f);
}
"""
let options = MTLCompileOptions()
options.fastMathEnabled = false
let library = try device.makeLibrary(source: source, options: options)
let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "probe")!)
let queue = device.makeCommandQueue()!
let names = ["add", "subtract", "multiply", "divide", "square root", "fused", "multiply then add", "less than"]
let count = 1 << 20
var state: UInt64 = 0x9E3779B97F4A7C15
func next() -> UInt32 {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17
    return UInt32(truncatingIfNeeded: state >> 16)
}

// ordinary: no intermediate value is denormal. any: every bit pattern. tiny: the first number is denormal.
for kind in ["ordinary", "any", "tiny"] {
    let input = device.makeBuffer(length: 12 * count, options: .storageModeShared)!
    let output = device.makeBuffer(length: 32 * count, options: .storageModeShared)!
    let x = input.contents().bindMemory(to: UInt32.self, capacity: 3 * count)
    for i in 0 ..< 3 * count {
        let r = next()
        if kind == "ordinary" { x[i] = (r & 0x807FFFFF) | ((97 + (next() % 60)) << 23) }
        else if kind == "any" { x[i] = r }
        else if i % 3 == 0 { x[i] = r & 0x807FFFFF }
        else { x[i] = (r & 0x807FFFFF) | ((120 + (next() % 14)) << 23) }
    }
    let commands = queue.makeCommandBuffer()!
    let encoder = commands.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(input, offset: 0, index: 0)
    encoder.setBuffer(output, offset: 0, index: 1)
    encoder.dispatchThreadgroups(MTLSize(width: count / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    if let e = commands.error { print("GPU error:", e); exit(1) }
    let y = output.contents().bindMemory(to: UInt32.self, capacity: 8 * count)
    var wrong = [Int](repeating: 0, count: 8), tiny = wrong
    var first = [String](repeating: "", count: 8)
    for i in 0 ..< count {
        let a = Float(bitPattern: x[3*i]), b = Float(bitPattern: x[3*i+1]), c = Float(bitPattern: x[3*i+2])
        let p: Float = a * b
        let sum: Float = a + b, difference: Float = a - b, quotient: Float = a / b, both: Float = p + c
        let root: Float = abs(a).squareRoot(), fused: Float = c.addingProduct(a, b), less: Float = a < b ? 1 : 0
        let cpu: [Float] = [sum, difference, p, quotient, root, fused, both, less]
        let small = a.isSubnormal || b.isSubnormal || c.isSubnormal || p.isSubnormal
        for k in 0 ..< 8 {
            let g = Float(bitPattern: y[8*i+k])
            if g.bitPattern == cpu[k].bitPattern || (g.isNaN && cpu[k].isNaN) { continue }
            wrong[k] += 1
            if small || cpu[k].isSubnormal { tiny[k] += 1 }
            else if first[k].isEmpty {
                first[k] = String(format: "a %08x b %08x c %08x cpu %08x gpu %08x", x[3*i], x[3*i+1], x[3*i+2], cpu[k].bitPattern, g.bitPattern)
            }
        }
    }
    for k in 0 ..< 8 { print("\(kind), \(names[k]): \(wrong[k]) of \(count) differ, \(tiny[k]) of them with a denormal number.", first[k]) }
}
