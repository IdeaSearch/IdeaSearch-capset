import json


__all__ = [
    "serialize_json",
    "deserialize_json",
]


serialize_json = lambda json_string: json.dumps(json_string, ensure_ascii=False)


deserialize_json = json.loads