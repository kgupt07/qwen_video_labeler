"""Download the text LLM once on an internet-enabled Scholar node, before GPU jobs."""
import argparse
import json
from pathlib import Path
from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', default='scholar_paths.json')
    parser.add_argument('--revision', default='main', help='Use a commit SHA to reproduce an older download')
    args = parser.parse_args()
    settings = json.loads(Path(args.settings).read_text())
    model = 'Qwen/Qwen2.5-3B-Instruct'
    path = snapshot_download(model, revision=args.revision,
        cache_dir=str(Path(settings['scratch']) / 'hf_cache'),
        allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'])
    info = dict(model=model, requested_revision=args.revision,
                resolved_revision=Path(path).name, path=str(Path(path).resolve()))
    Path('pose_llm_model.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps(info, indent=2))
    print('Saved pose_llm_model.json. GPU inference will use local files only.')


if __name__ == '__main__':
    main()
