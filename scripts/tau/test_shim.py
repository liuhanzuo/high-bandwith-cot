"""checks for scripts/tau/shim.py: XML/JSON call parsing, argument coercion, history sanitising"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shim  # noqa: E402

SCHEMAS = {"book_reservation": {"flight_id": {"type": "string"}, "passengers": {"type": "array"},
                                "payment_id": {"type": "string"}},
           "get_user_details": {"user_id": {"type": "string"}}}

XML = """<tool_call>
<function=get_user_details>
<parameter=user_id>
mia_li_3668
</parameter>
</function>
</tool_call>"""
calls = shim.parse_calls(XML, SCHEMAS)
assert calls == [("get_user_details", {"user_id": "mia_li_3668"})], calls

TWO = """I will book it.
<tool_call>
<function=book_reservation>
<parameter=flight_id>
HAT001
</parameter>
<parameter=passengers>
[{"first_name": "Mia", "last_name": "Li", "dob": "1990-01-01"}]
</parameter>
<parameter=payment_id>
credit_card_123
</parameter>
</function>
</tool_call>
<tool_call>
<function=get_user_details>
<parameter=user_id>mia_li_3668</parameter>
</function>
</tool_call>"""
calls = shim.parse_calls(TWO, SCHEMAS)
assert len(calls) == 2 and calls[0][0] == "book_reservation", calls
assert calls[0][1]["passengers"][0]["first_name"] == "Mia", calls
assert calls[1][1] == {"user_id": "mia_li_3668"}, calls

JSONCALL = '<tool_call>{"name": "get_user_details", "arguments": {"user_id": "x1"}}</tool_call>'
assert shim.parse_calls(JSONCALL, SCHEMAS) == [("get_user_details", {"user_id": "x1"})]

assert shim.parse_calls("just text, no call", SCHEMAS) == []
assert shim.parse_calls("</think>x<tool_call><function=get_user_details><parameter=user_id>a</parameter>"
                        "</function></tool_call>", SCHEMAS) == [("get_user_details", {"user_id": "a"})]

# structured history -> the XML text the model wrote
hist = shim.sanitize([
    {"role": "system", "content": "policy"},
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "get_user_details", "arguments": '{"user_id": "mia"}'}}]},
    {"role": "tool", "content": "name: Mia", "tool_call_id": "c1"},
])
assert hist[2]["content"].startswith("<tool_call>") and "<function=get_user_details>" in hist[2]["content"]
assert "<parameter=user_id>mia</parameter>" in hist[2]["content"], hist[2]
assert hist[3] == {"role": "tool", "content": "name: Mia"}, hist[3]

# content that already carries the call text is left alone (no double rendering)
same = shim.sanitize([{"role": "assistant", "content": '<tool_call><function=x></function></tool_call>',
                       "tool_calls": [{"function": {"name": "x", "arguments": "{}"}}]}])
assert same[0]["content"].count("<tool_call>") == 1, same

# multipart content
mp = shim.sanitize([{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}])
assert mp[0]["content"] == "a\nb", mp

# sessions: one id per growing conversation, a new one when the history does not extend
s = shim.Sessions(900)
a = s.get("t1", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], "u")
b = s.get("t1", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                 {"role": "assistant", "content": "x"}], "u")
c = s.get("t1", [{"role": "system", "content": "s"}, {"role": "user", "content": "other"}], "u")
assert a == b and a != c, (a, b, c)
d = s.get("t2", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], "u")
assert d.startswith("t2-"), d
print("ok")
