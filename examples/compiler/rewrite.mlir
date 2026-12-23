module {
  func.func @twice_square(%x: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %a = arith.addi %x, %zero : i32
    %b = arith.muli %a, %x : i32
    %c = arith.muli %x, %x : i32
    %unused = arith.addi %x, %x : i32
    %out = arith.addi %b, %c : i32
    return %out : i32
  }
}
