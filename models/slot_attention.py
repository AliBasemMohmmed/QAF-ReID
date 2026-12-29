def check_slots(net):
    # Both branches use the original PLOT modules, not a reimplementation.
    assert tuple(net.slots.shape) == (8,512)
    names = ("visual_parts","text_parts") if hasattr(net,"visual_parts") else ("slot_attention","slot_attention_t")
    return [type(getattr(net,n)).__name__ for n in names]
