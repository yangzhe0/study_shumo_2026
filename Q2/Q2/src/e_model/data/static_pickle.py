"""有限 opcode 的静态解释器：不导入 GLOBAL、不调用 REDUCE、不反序列化对象。
数值缓冲区只记录文件偏移及字节数；未知 opcode 立即失败。
用于本地附件的结构核查，不是通用恶意文件安全沙箱（有资源限额）。
"""
from dataclasses import dataclass
import pickletools

@dataclass
class Buffer:
    offset: int
    size: int

@dataclass(repr=False)
class Symbol:
    kind: object
    args: object
    state: object = None

def inspect_pickle(path):
    try:
        return _inspect_pickle(path)
    except (IndexError, KeyError, TypeError, AttributeError, EOFError) as exc:
        raise ValueError("Malformed or unsupported pickle structure") from exc


def _inspect_pickle(path):
    stack, memo = [], {}
    mark = object()
    size = path.stat().st_size
    def group():
        i = len(stack) - 1
        while i >= 0 and stack[i] is not mark:
            i -= 1
        if i < 0:
            raise ValueError("Missing MARK")
        values = stack[i+1:]
        del stack[i:]
        return values
    with path.open("rb") as f:
        for _ in range(2000000):
            code = f.read(1)
            if not code:
                raise ValueError("Missing STOP")
            op = pickletools.code2op.get(code.decode("latin1"))
            if op is None:
                raise ValueError("Unknown opcode")
            n = op.name
            if n in {"BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"}:
                width = {"BINBYTES":4,"SHORT_BINBYTES":1,"BINBYTES8":8,"BYTEARRAY8":8}[n]
                length = int.from_bytes(f.read(width), "little")
                arg = Buffer(f.tell(), length)
                if f.tell()+length > size:
                    raise ValueError("Truncated buffer")
                f.seek(length, 1)
                stack.append(arg)
                continue
            # Bound strings before pickletools allocates their contents.
            if n in {"BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8"}:
                width = {"BINUNICODE":4,"SHORT_BINUNICODE":1,"BINUNICODE8":8}[n]
                length = int.from_bytes(f.read(width), "little")
                if length > 1000000 or f.tell()+length > size:
                    raise ValueError("Oversized/truncated string")
                stack.append(f.read(length).decode("utf-8"))
                continue
            allowed = {"PROTO","FRAME","STOP","MARK","EMPTY_DICT","EMPTY_LIST","EMPTY_TUPLE",
                       "NONE","NEWTRUE","NEWFALSE","BININT","BININT1","BININT2","BINFLOAT",
                       "MEMOIZE","BINPUT","LONG_BINPUT","BINGET","LONG_BINGET","STACK_GLOBAL",
                       "REDUCE","BUILD","TUPLE","TUPLE1","TUPLE2","TUPLE3","APPEND","APPENDS",
                       "SETITEM","SETITEMS"}
            if n not in allowed:
                raise ValueError("Unsupported opcode: " + n)
            arg = op.arg.reader(f) if op.arg else None
            if n in {"PROTO","FRAME"}: continue
            if n == "STOP":
                if len(stack) != 1: raise ValueError("Invalid final stack")
                return stack[0]
            if n == "MARK": stack.append(mark)
            elif n == "EMPTY_DICT": stack.append({})
            elif n == "EMPTY_LIST": stack.append([])
            elif n == "EMPTY_TUPLE": stack.append(())
            elif n in {"NONE","NEWTRUE","NEWFALSE"}: stack.append({"NONE":None,"NEWTRUE":True,"NEWFALSE":False}[n])
            elif n in {"BININT","BININT1","BININT2","BINFLOAT"}: stack.append(arg)
            elif n == "MEMOIZE": memo[len(memo)] = stack[-1]
            elif n in {"BINPUT","LONG_BINPUT"}: memo[arg] = stack[-1]
            elif n in {"BINGET","LONG_BINGET"}: stack.append(memo[arg])
            elif n == "STACK_GLOBAL":
                name = stack.pop(); module = stack.pop()
                stack.append(Symbol("global", (module, name)))
            elif n == "REDUCE":
                args = stack.pop(); target = stack.pop()
                stack.append(Symbol(target, args))
            elif n == "BUILD":
                state = stack.pop()
                if not isinstance(stack[-1], Symbol): raise ValueError("Invalid BUILD")
                stack[-1].state = state
            elif n == "TUPLE": stack.append(tuple(group()))
            elif n in {"TUPLE1","TUPLE2","TUPLE3"}:
                k = int(n[-1]); values = tuple(stack[-k:]); del stack[-k:]; stack.append(values)
            elif n == "APPEND":
                value = stack.pop(); stack[-1].append(value)
            elif n == "APPENDS":
                values = group(); stack[-1].extend(values)
            elif n == "SETITEM":
                value = stack.pop(); key = stack.pop(); stack[-1][key] = value
            elif n == "SETITEMS":
                values = group()
                stack[-1].update(zip(values[::2], values[1::2]))
        raise ValueError("Opcode limit exceeded")

def summary(value):
    if isinstance(value, dict): return {k:summary(v) for k,v in value.items()}
    if isinstance(value, Symbol):
        if isinstance(value.state, tuple) and len(value.state) == 5:
            return {"shape": list(value.state[1])}
        if isinstance(value.kind, Symbol) and value.kind.args == ("numpy", "asarray"):
            def shape(x):
                if not isinstance(x, list): return []
                child = shape(x[0]) if x else []
                if any(shape(y) != child for y in x): raise ValueError("Ragged array")
                return [len(x)] + child
            return {"shape": shape(value.args[0])}
        if isinstance(value.kind, Symbol) and value.kind.args in {
            ("numpy._core.numeric", "_frombuffer"), ("numpy.core.numeric", "_frombuffer")
        }:
            return {"shape": list(value.args[2])}
        return {"symbolic": True}
    if isinstance(value, (list, tuple)): return {"length":len(value)}
    if isinstance(value, Buffer): return {"bytes":value.size}
    return {"type":type(value).__name__}
