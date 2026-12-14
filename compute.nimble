# Package

version       = "0.1.0"
author        = "Gods & Golem, Inc"
description   = "One meaning per tensor operation across devices: the device, buffer and view types, the operation set with its CPU reference, device selection, and the conformance tests every backend must pass."
license       = "Apache-2.0"
srcDir        = "src"

# Dependencies
requires "nim >= 2.2.8"
requires "results >= 0.5.0"

task test, "Run the test suite":
  exec "nim test"
