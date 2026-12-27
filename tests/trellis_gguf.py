"""Read the GGUF type and data offsets for mixed trellis test fixtures."""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-tools"))
from glm53_quantize import align, read_u32, read_u64, read_gguf_string, skip_gguf_value
from glm53_validate_gguf import read_selected_metadata

TQ2, TQ2_5 = 128, 129
ROUTED = re.compile(r"(blk\.(\d+)|mtp)\.ffn_(gate|up|down)_exps\.weight")


def scan(path):
    meta, slots, tensors = {}, {}, {}
    with open(path, "rb") as f:
        if f.read(8) != b"GGUF\x03\0\0\0":
            raise ValueError(f"{path}: expected GGUF v3")
        nt = read_u64(f, "tensors")
        for _ in range(read_u64(f, "metadata")):
            key = read_gguf_string(f, "key")
            kind = read_u32(f, "kind")
            if key in ("general.alignment","general.architecture","general.name",
                       "general.source.revision","deepseek41.quantization","mistral5.variant"):
                slots[key] = f.tell()
                meta[key] = read_selected_metadata(f, kind)
            else:
                skip_gguf_value(f,kind)
        for _ in range(nt):
            name = read_gguf_string(f,"name")
            dims = tuple(read_u64(f,"dim") for _ in range(read_u32(f,"ndim")))
            pos = f.tell()
            kind = read_u32(f,"type")
            off = read_u64(f,"offset")
            if name in tensors:
                raise ValueError(f"duplicate tensor {name}")
            tensors[name] = (dims,kind,pos,off)
        base = align(f.tell(), meta.get("general.alignment",32))
    return meta, slots, {k:(d,t,p,base+o) for k,(d,t,p,o) in tensors.items()}
