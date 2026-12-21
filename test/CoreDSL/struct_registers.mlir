// RUN: shortnail-opt %s | shortnail-opt | FileCheck %s

// CHECK-LABEL: coredsl.isax "StructRegisters"
coredsl.isax "StructRegisters" {
  // CHECK: coredsl.register local @SINGLE  : !hw.struct<x: ui32, n: !hw.struct<y: si8>>
  coredsl.register local @SINGLE : !hw.struct<x: ui32, n: !hw.struct<y: si8>>
  // CHECK: coredsl.register local @ARRAY[4]  : !hw.struct<x: ui32, y: si8>
  coredsl.register local @ARRAY[4] : !hw.struct<x: ui32, y: si8>
  // CHECK: coredsl.alias @ALIAS = @ARRAY[1:0]
  coredsl.alias @ALIAS = @ARRAY[1:0]

  // CHECK-LABEL: func.func @accesses
  // CHECK-SAME: %[[I:.*]]: ui1
  func.func @accesses(%i : ui1) {
    // CHECK: %[[SINGLE:.*]] = coredsl.get @SINGLE : !hw.struct<x: ui32, n: !hw.struct<y: si8>>
    %0 = coredsl.get @SINGLE : !hw.struct<x: ui32, n: !hw.struct<y: si8>>
    // CHECK: coredsl.set @SINGLE = %[[SINGLE]] : !hw.struct<x: ui32, n: !hw.struct<y: si8>>
    coredsl.set @SINGLE = %0 : !hw.struct<x: ui32, n: !hw.struct<y: si8>>
    // CHECK: %[[ELEM:.*]] = coredsl.get @ALIAS[%[[I]] : ui1] : !hw.struct<x: ui32, y: si8>
    %1 = coredsl.get @ALIAS[%i : ui1] : !hw.struct<x: ui32, y: si8>
    // CHECK: coredsl.set @ARRAY[3] = %[[ELEM]] : !hw.struct<x: ui32, y: si8>
    coredsl.set @ARRAY[3] = %1 : !hw.struct<x: ui32, y: si8>
    // Ranges are accessed as unsigned integer
    // CHECK: %[[RANGE:.*]] = coredsl.get @ARRAY[%[[I]] : ui1, 1:0] : ui80
    %2 = coredsl.get @ARRAY[%i : ui1, 1:0] : ui80
    // CHECK: coredsl.set @ARRAY[0:1] = %[[RANGE]] : ui80
    coredsl.set @ARRAY[0:1] = %2 : ui80
    return
  }
}
