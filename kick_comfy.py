#!/usr/bin/env python3
"""ComfyUI の API にプロンプトを1行ずつ投入する。

ワークフローは ComfyUI の「Save (API Format)」で書き出した JSON を使う。
_meta.title に --keyword（デフォルト "positive"）を含む CLIPTextEncode ノードの
text をプロンプトファイルの各行で差し替えて、/prompt にキューイングする。

--images を指定すると、フォルダ直下の画像を ComfyUI にアップロードし、
class_type が LoadImage のノードに1枚ずつ設定する。--prompt も指定した場合は
画像 × プロンプトの全組み合わせを、省略した場合はワークフロー内のプロンプトのまま投入する。
"""
import argparse
import copy
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid


def load_prompts(path):
    """空行と # から始まる行を除いたプロンプトのリストを返す。"""
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            prompts.append(line)
    return prompts


def find_positive_node(workflow, keyword):
    """_meta.title に keyword を含む CLIPTextEncode ノードの ID を返す。見つからなければ None。"""
    found = []
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        title = node.get("_meta", {}).get("title", "")
        if keyword.lower() in title.lower() and "text" in node.get("inputs", {}):
            found.append(node_id)
    if len(found) > 1:
        print(f"警告: タイトルに '{keyword}' を含むノードが複数あります: {found}", file=sys.stderr)
        return None
    return found[0] if found else None


DEFAULT_PROMPT = "data/prompts/prompt.txt"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def list_images(folder):
    """フォルダ直下の画像ファイルのパスを名前順で返す。"""
    return [
        os.path.join(folder, name)
        for name in sorted(os.listdir(folder))
        if name.lower().endswith(IMAGE_EXTS) and os.path.isfile(os.path.join(folder, name))
    ]


def find_load_image_nodes(workflow):
    """class_type が LoadImage のノード ID のリストを返す。"""
    return [
        node_id for node_id, node in workflow.items()
        if isinstance(node, dict) and node.get("class_type") == "LoadImage"
    ]


SEED_KEYS = ("seed", "noise_seed")


def find_seed_inputs(workflow):
    """seed / noise_seed を数値で持つ (ノードID, キー) のリストを返す。"""
    found = []
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs", {})
        for key in SEED_KEYS:
            if isinstance(inputs.get(key), int):
                found.append((node_id, key))
    return found


def queue_prompt(endpoint, workflow):
    url = endpoint.rstrip("/") + "/prompt"
    req = urllib.request.Request(
        url,
        data=json.dumps({"prompt": workflow}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as res:
        return json.loads(res.read())


def upload_image(endpoint, path):
    """画像を ComfyUI の input フォルダに送り、LoadImage に設定する名前を返す。

    同名で内容の異なるファイルがある場合は ComfyUI 側で別名が付くので、応答の名前を使う。
    """
    boundary = uuid.uuid4().hex
    filename = os.path.basename(path).replace('"', "%22")
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    with open(path, "rb") as f:
        content = f.read()
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    )
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/upload/image",
        data=head.encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8"),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req) as res:
        info = json.loads(res.read())
    sub = info.get("subfolder", "")
    return f"{sub}/{info['name']}" if sub else info["name"]


def get_json(endpoint, path):
    with urllib.request.urlopen(endpoint.rstrip("/") + path) as res:
        return json.loads(res.read())


def output_files(entry):
    """history エントリから出力画像のパスを取り出す。"""
    files = []
    for out in entry.get("outputs", {}).values():
        for img in out.get("images", []):
            if img.get("type") == "output":
                sub = img.get("subfolder", "")
                files.append(f"{sub}/{img['filename']}" if sub else img["filename"])
    return files


def wait_all(endpoint, jobs, interval):
    """投入したジョブがすべて終わるまで /history をポーリングして進捗を表示する。"""
    total = len(jobs)
    pending = dict(jobs)  # prompt_id -> 表示用ラベル
    errors = 0
    start = time.time()
    print(f"完了待ち: {total} 件（{interval} 秒ごとに確認）")
    while pending:
        time.sleep(interval)
        for pid in list(pending):
            try:
                hist = get_json(endpoint, f"/history/{pid}")
            except urllib.error.URLError as e:
                print(f"確認に失敗しました: {e}", file=sys.stderr)
                break
            entry = hist.get(pid)
            if not entry:
                continue  # まだ実行中か待機中
            status = entry.get("status", {})
            failed = status.get("status_str") == "error"
            if not (status.get("completed") or failed):
                continue
            label = pending.pop(pid)
            done = total - len(pending)
            elapsed = int(time.time() - start)
            if failed:
                errors += 1
                print(f"[完了 {done}/{total}] {elapsed}s エラー {label}", file=sys.stderr)
            else:
                files = ", ".join(output_files(entry)) or "(出力なし)"
                print(f"[完了 {done}/{total}] {elapsed}s {label} -> {files}")
    print(f"すべて完了しました（エラー {errors} 件, {int(time.time() - start)}s）")
    return errors


def main():
    parser = argparse.ArgumentParser(description="ComfyUI にプロンプトをバッチ投入する")
    parser.add_argument("--workflow", default="data/workflows/my-flux2-simple.json",
                        help="API 形式のワークフロー JSON")
    parser.add_argument("--prompt", default=None,
                        help="1行1プロンプトのテキストファイル（# から始まる行は無視）。"
                             f"省略時は {DEFAULT_PROMPT}、--images 指定時はワークフロー内のプロンプトを使う")
    parser.add_argument("--images", default=None,
                        help="LoadImage ノードに設定する画像のフォルダ（直下の画像を1枚ずつ投入）")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8188/",
                        help="ComfyUI のエンドポイント")
    parser.add_argument("--keyword", default="positive",
                        help="差し替え対象ノードを探す _meta.title のキーワード")
    parser.add_argument("--wait", action="store_true",
                        help="投入後、すべてのジョブが終わるまで進捗を表示して待つ")
    parser.add_argument("--interval", type=float, default=5.0,
                        help="--wait 時の確認間隔（秒）")
    args = parser.parse_args()
    # ファイルにリダイレクトしても進捗が逐次出るように
    sys.stdout.reconfigure(line_buffering=True)

    with open(args.workflow, encoding="utf-8") as f:
        workflow = json.load(f)

    images = [None]  # None は画像を差し替えない
    image_nodes = []
    if args.images is not None:
        if not os.path.isdir(args.images):
            print(f"警告: フォルダが見つかりません: {args.images}", file=sys.stderr)
            sys.exit(1)
        images = list_images(args.images)
        if not images:
            print(f"警告: {args.images} に画像ファイルがありません。", file=sys.stderr)
            sys.exit(1)
        image_nodes = find_load_image_nodes(workflow)
        if not image_nodes:
            print("警告: class_type が LoadImage のノードが見つかりません。停止します。", file=sys.stderr)
            sys.exit(1)

    # --images のみの場合はワークフロー内のプロンプトをそのまま使う
    replace_prompt = args.prompt is not None or args.images is None
    node_id = None
    prompts = [None]
    if replace_prompt:
        node_id = find_positive_node(workflow, args.keyword)
        if node_id is None:
            print(f"警告: _meta.title に '{args.keyword}' を含むテキストノードが見つかりません。停止します。",
                  file=sys.stderr)
            sys.exit(1)
        prompt_path = args.prompt if args.prompt is not None else DEFAULT_PROMPT
        prompts = load_prompts(prompt_path)
        if not prompts:
            print(f"警告: {prompt_path} に有効なプロンプトがありません。", file=sys.stderr)
            sys.exit(1)

    seed_inputs = find_seed_inputs(workflow)
    if not seed_inputs:
        print("警告: seed / noise_seed を持つノードが見つかりません。停止します。", file=sys.stderr)
        sys.exit(1)

    if replace_prompt:
        print(f"対象ノード: {node_id} ({workflow[node_id]['_meta']['title']}), プロンプト数: {len(prompts)}")
    if image_nodes:
        print(f"画像ノード: {', '.join(image_nodes)}, 画像数: {len(images)}")
    jobs = {}
    print("seed: " + ", ".join(f"{n}.{k}={workflow[n]['inputs'][k]}" for n, k in seed_inputs))
    total = len(images) * len(prompts)
    i = 0
    for image in images:
        image_name = None
        for text in prompts:
            i += 1
            wf = copy.deepcopy(workflow)
            if text is not None:
                wf[node_id]["inputs"]["text"] = text
            # ワークフローの seed を起点に 1 ずつ増やす
            for n, k in seed_inputs:
                wf[n]["inputs"][k] = workflow[n]["inputs"][k] + (i - 1)
            seed = wf[seed_inputs[0][0]]["inputs"][seed_inputs[0][1]]
            try:
                if image is not None and image_name is None:
                    image_name = upload_image(args.endpoint, image)
                for n in image_nodes:
                    wf[n]["inputs"]["image"] = image_name
                res = queue_prompt(args.endpoint, wf)
            except urllib.error.HTTPError as e:
                print(f"[{i}/{total}] エラー {e.code}: {e.read().decode('utf-8', 'replace')}",
                      file=sys.stderr)
                sys.exit(1)
            except urllib.error.URLError as e:
                print(f"接続できません ({args.endpoint}): {e.reason}", file=sys.stderr)
                sys.exit(1)
            pid = res.get("prompt_id")
            label = ": ".join(x for x in (f"seed={seed}", image_name, text) if x is not None)
            jobs[pid] = label
            print(f"[{i}/{total}] queued {pid} {label}")

    if args.wait:
        try:
            errors = wait_all(args.endpoint, jobs, args.interval)
        except KeyboardInterrupt:
            print("\n待機を中断しました（ジョブはキューに残っています）", file=sys.stderr)
            sys.exit(130)
        sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()

# python3 kick_comfy.py --prompt ./data/prompts/evaluations.txt --workflow ./data/workflows/my-flux2-simple-instance.json --wait
# python3 kick_comfy.py --images ./images/__tmp/ --workflow ./data/workflows/xl-retache-simple.json --wait
