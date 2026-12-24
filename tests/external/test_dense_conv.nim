## Independent scatter oracle for the transposed path and explicit left padding.
import std/[os, options, math]
import compute
import llm_quantize/codec/fp16

let selected = selectDevice(if paramCount()>0: paramStr(1) else: "auto")
if selected.isErr: quit($selected.error, 1)
let dev = selected.get
if dev.backend.conv1d.isNil and paramCount()==0: quit("No dense conv1d", 0)

proc make(shape: seq[int], vals: seq[float32], half=false, aligned=false): View =
  let dt = if half: dtFloat16 else: dtFloat32
  let size = dtypeSize(dt)
  let buf = allocBuffer(dev, (vals.len+2)*size).get
  var bytes = newSeq[byte](vals.len*size)
  for i, a in vals:
    if half:
      var h = halfFromFloat32(a)
      copyMem(addr bytes[i*size], addr h, size)
    else:
      copyMem(addr bytes[i*size], unsafeAddr vals[i], size)
  let offset = if aligned: 0 else: size
  writeBytes(buf, offset, bytes).get
  viewOf(buf, dt, shape, offset=offset).get

proc values(n: int): seq[float32] =
  for i in 0..<n: result.add float32(i mod 13 - 6)/8

proc run(k,d,left,stride: int, half, fused: bool, oc=9, t=71, ic=3, aligned=false) =
  let n = if stride==0: t+left-(k-1)*d else: (t-1)*stride+k
  let a=values(ic*t)
  let b=values(oc*ic*k)
  let bias=values(oc)
  let skip=values(oc*n)
  var refout=newSeq[float32](oc*n)
  for o in 0..<oc:
    for i in 0..<ic:
      for j in 0..<t:
        for h in 0..<k:
          let dest=if stride==0: j+left-h*d else: j*stride+h
          if dest>=0 and dest<n:
            refout[o*n+dest]+=a[i*t+j]*b[(o*ic+i)*k+h]
    if fused:
      for j in 0..<n: refout[o*n+j]+=bias[o]+skip[o*n+j]
  let x=make(@[ic,t],a,aligned=aligned)
  let w=make(@[oc,ic,k],b,half,aligned)
  let y=make(@[oc,n],skip)
  let bv=if fused: some(make(@[oc],bias)) else: none(View)
  let rv=if fused: some(make(@[oc,n],skip)) else: none(View)
  if stride==0:
    conv1d(x,w,y,d,left,bv,rv).get
  else:
    transposedConv1d(x,w,y,stride,bv,rv).get
  doAssert conv1d(x,w,y,0).isErr
  doAssert conv1d(x,w,y,d,left,residual=some(y)).isErr
  doAssert transposedConv1d(x,w,y,0).isErr
  doAssert conv1d(x,w,y,high(int)).isErr
  let raw=readBytes(y.buffer,0,y.buffer.byteLen).get
  var actual=newSeq[float32](oc*n+2)
  copyMem(addr actual[0],unsafeAddr raw[0],raw.len)
  doAssert actual[0]==0 and actual[^1]==0
  for i,v in refout:
    doAssert actual[i+1]==v, $k & "/" & $d & "/" & $stride & " at " & $i & " got " & $actual[i+1] & " expected " & $v

for half in [false,true]:
  for fused in [false,true]:
    run(1,1,0,0,half,fused)
    for d in [1,3,9]:
      run(7,d,6*d,0,half,fused)
      run(7,d,0,0,half,fused)
    for stride in [2,3,4,5,8]:
      run(2*stride,1,0,stride,half,fused)
for fused in [false,true]:
  run(1,1,0,0,true,fused,36,68)
  for d in [1,3,9]: run(7,d,0,0,true,fused,36,68+6*d)
  for stride in [2,3,4,5,8]:
    for t in [4,5,6,7,32]:
      run(2*stride,1,0,stride,false,fused,36,t)
  # Even FP16 channels and aligned FP32 inputs exercise the optional
  # two-channel Vulkan projection. Odd dimensions above test its fallback.
  for ic in [2, 6, 32]:
    run(1,1,0,0,true,fused,36,68,ic,true)
echo dev.caps.name, ": 112 dense conv1d cases passed"

# The second convolution consumes the activation without an intermediate read.
for useBias in [false,true]:
  let src = values(3*131)
  let x = make(@[3,131],src)
  let a = make(@[3],@[0.25'f32,1,2])
  let inv = make(@[3],@[1.5'f32,0.25,2])
  let b = make(@[3],@[0.25'f32,0.25,0.25])
  let act = make(@[3,131],newSeq[float32](src.len))
  let w = make(@[1,3,1],@[1'f32,1,1],true)
  let y = make(@[1,131],newSeq[float32](131))
  doAssert snakeBeta(x,a,inv,x).isErr
  doAssert snakeBeta(x,y,inv,act).isErr
  snakeBeta(x,a,inv,act,if useBias: some(b) else: none(View)).get
  conv1d(act,w,y).get
  let raw = readBytes(y.buffer,4,131*4).get
  var got = newSeq[float32](131)
  copyMem(addr got[0],unsafeAddr raw[0],raw.len)
  for t in 0..<131:
    var refout = 0.0
    for ch in 0..<3:
      let z = float(src[ch*131+t]) + (if useBias: 0.25 else: 0.0)
      let s = sin(z*[0.25,1.0,2.0][ch])
      refout += z + s*s*[1.5,0.25,2.0][ch]
    # Mali GLSL sin differs by up to 2.5e-5 after the three-channel sum.
    doAssert abs(refout-float(got[t])) < 2e-5 + 1e-5*abs(refout), $t & ": " & $got[t] & " vs " & $refout
echo dev.caps.name, ": SnakeBeta + pointwise passed"
