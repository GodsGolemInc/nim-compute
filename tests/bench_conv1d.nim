## Representative Qwen3-TTS DAC shapes. Time only warm dispatch through sync.
import std/[os, monotimes, times, algorithm]
import compute
import llm_quantize/codec/fp16

let dev = selectDevice(if paramCount()>0: paramStr(1) else: "auto").get
for (t, channels) in [(256,768),(1280,384),(5120,192),(15360,96)]:
  for k in [1,7]:
    let x = newView(dev,dtFloat32,[channels,t+k-1]).get
    let w = newView(dev,dtFloat16,[channels,channels,k]).get
    let y = newView(dev,dtFloat32,[channels,t]).get
    var input = newSeq[float32](x.numel)
    for i in 0..<input.len: input[i]=float32(i mod 7 - 3)/8
    var weight = newSeq[HalfBits](w.numel)
    for i in 0..<weight.len: weight[i]=halfFromFloat32(float32(i mod 11-5)/32)
    writeBytes(x.buffer,0,toOpenArray(cast[ptr UncheckedArray[byte]](addr input[0]),0,input.len*4-1)).get
    writeBytes(w.buffer,0,toOpenArray(cast[ptr UncheckedArray[byte]](addr weight[0]),0,weight.len*2-1)).get
    template measure(label: string, op: untyped) =
      block:
        var ms: seq[float]
        for rep in 0..3:
          let start = getMonoTime()
          op
          sync(dev).get
          if rep>0: ms.add float((getMonoTime()-start).inMicroseconds)/1000
        ms.sort()
        let raw = readBytes(y.buffer,0,4).get
        var got, expected: float32
        copyMem(addr got, unsafeAddr raw[0],4)
        for i in 0..<channels:
          for j in 0..<k:
            expected+=input[i*(t+k-1)+j]*halfToFloat32(weight[i*k+j])
        doAssert abs(got-expected)<0.0001
        echo label," t=",t," c=",channels," k=",k," median_ms=",ms[1]
    measure("direct", conv1d(x,w,y).get)
    if k==1:
      let matrix=viewOf(w.buffer,dtFloat16,[channels,channels]).get
      measure("gemm",gemm(matrix,x,y).get)
