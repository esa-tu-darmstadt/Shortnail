// RUN: shortnail-opt %s -coredsl-explode-struct-values | FileCheck %s

// CHECK-LABEL: coredsl.isax "UnsupportedOps"
coredsl.isax "UnsupportedOps" {
  coredsl.register local @S : !hw.struct<x: ui32, y: si8>
  coredsl.register local @N : !hw.struct<o: !hw.struct<x: ui32, y: si8>>

  // Structs are extracted and created at operations that are not converted
  // CHECK-LABEL: func.func @array(
  // CHECK-SAME: %[[ARR:.*]]: !hw.array<2x{{.*}}>, %[[I:.*]]: i1)
  func.func @array(%arr : !hw.array<2x!hw.struct<x: ui32, y: si8>>, %i : i1) -> si8 {
    // CHECK-NEXT: %[[S:.*]] = hw.array_get %[[ARR]][%[[I]]]
    // CHECK: %[[Y:.*]] = hw.struct_extract %[[S]]["y"] : !hw.struct<x: ui32, y: si8>
    // CHECK: return %[[Y]] : si8
    %0 = hw.array_get %arr[%i] : !hw.array<2x!hw.struct<x: ui32, y: si8>>, i1
    %1 = hw.struct_extract %0["y"] : !hw.struct<x: ui32, y: si8>
    return %1 : si8
  }

  // Both structs consist of the same scalars
  // CHECK-LABEL: func.func @sameScalars(
  // CHECK-SAME: %[[X:.*]]: ui32, %[[Y:.*]]: si8)
  func.func @sameScalars(%x : ui32, %y : si8) {
    // CHECK-DAG: coredsl.set @S = %{{.*}} : !hw.struct<x: ui32, y: si8>
    // CHECK-DAG: coredsl.set @N = %{{.*}} : !hw.struct<o: !hw.struct<x: ui32, y: si8>>
    %0 = hw.struct_create (%x, %y) : !hw.struct<x: ui32, y: si8>
    %1 = hw.struct_create (%0) : !hw.struct<o: !hw.struct<x: ui32, y: si8>>
    coredsl.set @N = %1 : !hw.struct<o: !hw.struct<x: ui32, y: si8>>
    coredsl.set @S = %0 : !hw.struct<x: ui32, y: si8>
    return
  }
}
