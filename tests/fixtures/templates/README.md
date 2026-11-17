Chat templates of models whose tokenizer is not in the repository's model directories, copied verbatim for
tests/test_chat_template_native.py. qwen3-coder-30b-a3b-instruct.jinja: Qwen/Qwen3-Coder-30B-A3B-Instruct at commit
b2cff646eb4bb1d68355c01b18ae02e7cf42d120 (chat_template.jinja), Apache-2.0 (the model's LICENSE).
thinking_stand_in.jinja: written for tests/test_server_messages.py (no model's template): a thinking block the
generation prompt opens, the enable_thinking switch and XML tool calls, so the server's thinking path is tested
without any model's files beyond a tokenizer.
