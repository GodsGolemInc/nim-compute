## One meaning per tensor operation across devices.
##
## Import this module, not a backend: it gives the device, buffer and view
## types, the operations, and `selectDevice`.

import compute/[ops, select]
export ops, select
