## The failure value of every public proc in compute: a kind to branch on and a message to read. The same shape as
## ml_core's `MlCoreError`, so a caller can wrap one in the other without
## losing the kind.

import results
export results

type
  ComputeErrorKind* = enum
    cekShape        ## dims, strides or extents that do not fit together
    cekDtype        ## a dtype the operation does not take
    cekUnsupported  ## the device has no implementation of the operation
    cekDevice       ## views on different devices, or a device not compiled in
    cekOutOfMemory  ## the device could not allocate
    cekBackend      ## the vendor API reported a failure
    cekRefused      ## the device has the operation, but does not allow it to this caller;
                    ## appended last, as the kinds are numbered
                    ## on the wire
    cekConnection   ## the connection to a remote device ended, or could not be made, before the
                    ## device answered (COMPUTE-ER-01); appended last, but not one
                    ## of the numbers on the wire: it is the client's word for a silence, so a device
                    ## never answers with it

  ComputeError* = object
    kind*: ComputeErrorKind
    msg*: string

func computeErr*(kind: ComputeErrorKind, msg: string): ComputeError {.raises: [].} =
  ComputeError(kind: kind, msg: msg)

func `$`*(e: ComputeError): string {.raises: [].} =
  $e.kind & ": " & e.msg
