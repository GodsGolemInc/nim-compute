import std/[math, os]
import compute

proc floats(v: View): seq[float32] =
  var bytes = readBytes(v.buffer, v.offset, v.numel * 4).get
  result = newSeq[float32](v.numel)
  if v.numel > 0: copyMem(addr result[0], addr bytes[0], bytes.len)

proc upload(dev: Device, values: seq[float32]): View =
  result = newView(dev, dtFloat32, [values.len]).get
  var copied = values
  var bytes = newSeq[byte](values.len * 4)
  if values.len > 0: copyMem(addr bytes[0], addr copied[0], bytes.len)
  writeBytes(result.buffer, 0, bytes).get

let selected = selectDevice(if paramCount() > 0: paramStr(1) else: "auto")
if selected.isErr: quit($selected.error, 1)
let dev = selected.get
if dev.backend.gemvQ4K.isNil and paramCount() == 0:
  quit("Selected device has no Q4_K operation", 0)
const rows = 37
const cols = 512
var packed = newSeq[byte](rows*288)
var expected = newSeq[float32](rows)
var input = newSeq[float32](cols)
for i in 0..<cols: input[i] = float32(i mod 7 - 3) / 8
for row in 0..<rows:
  for b in 0..1:
    let off = (2*row+b)*144
    packed[off+1] = 0x20 # 1/128
    packed[off+3] = 0x24 # 1/64
    for g in 0..7:
      let sc = (row+g*11+b*17) mod 64
      let mn = (row*3+g*5+b*13) mod 64
      let i = off+4+(g mod 4)
      if g < 4:
        packed[i] = byte(sc)
        packed[i+4] = byte(mn)
      else:
        packed[i] = packed[i] or byte((sc shr 4) shl 6)
        packed[i+4] = packed[i+4] or byte((mn shr 4) shl 6)
        packed[i+8] = byte((sc mod 16)+16*(mn mod 16))
      for j in 0..31:
        let q = (g+row+b+j) mod 16
        let p = off+16+32*(g div 2)+j
        packed[p] = packed[p] or byte(q shl (4*(g mod 2)))
        expected[row] += input[b*256+g*32+j]*float32(sc*q-2*mn)/128
let w = allocBuffer(dev,packed.len).get
writeBytes(w,0,packed).get
let x = upload(dev,input)
let y = newView(dev,dtFloat32,[rows]).get
doAssert gemvQ4K(w,x.buffer,y.buffer,rows,cols-1).isErr
doAssert gemvQ4K(w,x.buffer,y.buffer,rows+1,cols).isErr
doAssert gemvQ4K(w,x.buffer,y.buffer,rows,cols).isOk
doAssert floats(y) == expected
doAssert gemvQ4K(w, x.buffer, y.buffer, rows, cols, silu=true).isOk
let activated = floats(y)
for i, value in expected:
  doAssert abs(activated[i] - value/(1+exp(-value))) < 1e-4
doAssert gemvQ4K(w, x.buffer, y.buffer, high(int), cols).isErr
doAssert gemvQ4K(w, x.buffer, y.buffer, rows, 0).isErr
doAssert gemvQ4K(nil, x.buffer, y.buffer, rows, cols).isErr
doAssert floats(y) == activated
let unsupported = Device(caps: Capabilities(name: "test"))
let stubW = Buffer(device: unsupported, byteLen: 144)
let stubX = Buffer(device: unsupported, byteLen: 1024)
let stubY = Buffer(device: unsupported, byteLen: 4)
doAssert gemvQ4K(stubW, stubX, stubY, 1, 256).error.kind == cekUnsupported
doAssert gemvQ4K(stubW, x.buffer, stubY, 1, 256).error.kind == cekDevice
let square = Buffer(device: unsupported, byteLen: 144*256)
doAssert gemvQ4K(square, stubX, stubX, 256, 256).error.kind == cekShape
echo dev.caps.name, ": Q4_K and fused SiLU passed"
