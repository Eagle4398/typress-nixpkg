{
  pkgs,
  ...
}:
let
  typress-model = import ./typress-model.nix {
    inherit pkgs;
  };

  # typress is written for old transformers version.
  transformers-pin = pkgs.python3.override {
    packageOverrides = self: super: {
      huggingface-hub = self.buildPythonPackage rec {
        pname = "huggingface-hub";
        version = "0.34.4";
        format = "wheel";
        src = pkgs.fetchurl {
          url = "https://files.pythonhosted.org/packages/39/7b/bb06b061991107cd8783f300adff3e7b7f284e330fd82f507f2a1417b11d/huggingface_hub-${version}-py3-none-any.whl";
          hash = "sha256-mzZdeBc5yT/5DDWYRCIb7vBIQD8bwfHBI8GRJXw8iQo=";
        };
        nativeBuildInputs = [ self.pythonRelaxDepsHook ];
        pythonRemoveDeps = [ "hf-xet" ];
        dependencies = [
          self.filelock
          self.fsspec
          self.packaging
          self.pyyaml
          self.requests
          self.tqdm
          self.typing-extensions
        ];
        doCheck = false;
        pythonImportsCheck = [ "huggingface_hub" ];
      };
      transformers = super.transformers.overridePythonAttrs (old: {
        version = "4.54.1";
        src = super.fetchPypi {
          pname = "transformers";
          version = "4.54.1";
          hash = "sha256-slUbuXkD8TvZDJRn0KFE1Byk0ULe/ARKmVArt3xcEFI=";
        };
        doCheck = false;
        # huggingface version mismatch
        nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [
          pkgs.python3Packages.pythonRelaxDepsHook
        ];
        pythonRelaxDeps = [ "huggingface-hub" ];

        dependencies = (old.dependencies or [ ]) ++ [
          pkgs.python3Packages.requests
        ];
      });
      tokenizers = super.tokenizers.overridePythonAttrs (old: rec {
        version = "0.21.0";
        src = pkgs.fetchFromGitHub {
          owner = "huggingface";
          repo = "tokenizers";
          tag = "v${version}";
          hash = "sha256-G65XiVlvJXOC9zqcVr9vWamUnpC0aa4kyYkE2v1K2iY=";
        };
        cargoDeps = pkgs.rustPlatform.fetchCargoVendor {
          pname = "tokenizers";
          inherit version src;
          sourceRoot = "${src.name}/bindings/python";
          hash = "sha256-jj5nuwxlfJm1ugYd5zW+wjyczOZHWCmRGYpmiMDqFlk=";
        };
        doCheck = false;

        # huggingface-hub is pinned to not a version in 26.05
        nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [
          pkgs.python3Packages.pythonRelaxDepsHook
        ];
        pythonRelaxDeps = [ "huggingface-hub" ];
        # old tokenizer version uses C code that errors with gnu23
        env = (old.env or { }) // {
          NIX_CFLAGS_COMPILE = "-std=gnu17 -Wno-incompatible-pointer-types";
        };
      });
      # accelerate's test suite pulls in evaluate -> datasets, which requires
      # a newer huggingface-hub than our 0.34.4 pin (e.g. datasets 5.1.0 on 26.11).
      accelerate = super.accelerate.overridePythonAttrs (_: {
        doCheck = false;
      });

      torch-bin = super.torch-bin.overridePythonAttrs (old: {

        passthru = (old.passthru or { }) // {
          cudaSupport = true;
          cudaPackages = pkgs.cudaPackages;
          rocmSupport = false;
          rocmPackages = { };
        };

      });

      torch = self.torch-bin;

      # torchvision derivation is erroring at 26-06-29 nixpkgs 26.05
      torchvision = super.torchvision-bin.overridePythonAttrs (old: {
        passthru = (old.passthru or { }) // {
          cudaPackages = pkgs.cudaPackages;
        };
      });

    };
  };

  typress-server-script =
    pkgs.writers.makePythonWriter transformers-pin transformers-pin.pkgs transformers-pin.pkgs
      "typress-server"
      {
        libraries = with transformers-pin.pkgs; [
          transformers
          accelerate
          torch
          flask
          pillow
        ];
        # TODO: it is probably more elegant to link the model position statically into  the
        # nix store location of the package, copy over a .py file referencing the static
        # location such that I don't need to ignore all of these warnings
        flakeIgnore = [
          "E501"
          "E302"
          "E305"
          "E303"
          "E226"
          "W293"
          "W291"
        ];
      }
      ''
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        from flask import Flask, request, jsonify
        from PIL import Image
        import torch
        import base64
        import io

        app = Flask(__name__)

        print(f"CUDA available: {torch.cuda.is_available()}")

        processor = TrOCRProcessor.from_pretrained("${typress-model}")
        model = VisionEncoderDecoderModel.from_pretrained(
            "${typress-model}",
            device_map="auto",
            torch_dtype="auto",
        )
        model.eval()

        print(f"[INIT] Model dtype: {model.dtype}")
        print(f"[INIT] First layer dtype: {next(model.parameters()).dtype}")
        print(f"[INIT] Model config: {model.config}")

        @app.route('/generate', methods=['POST'])
        def generate():
            image_b64 = request.json.get('image', "")

            print(f"\n{'='*60}")
            print(f"[REQUEST] Received image ({len(image_b64)} b64 chars)")

            image_bytes = base64.b64decode(image_b64)
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

            print(f"[IMAGE] Size: {image.size}, mode: {image.mode}")

            pixel_values = processor(
                images=image, return_tensors="pt"
            ).pixel_values.to(model.device)

            print(f"[TOKENIZED] pixel_values shape: {pixel_values.shape}")

            generated_ids = model.generate(pixel_values)
            generated_text = processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )

            print(f"[OUTPUT] Generated: {generated_text}")
            print(f"{'='*60}\n")

            return jsonify({"response": generated_text[0]})

        if __name__ == '__main__':
            app.run(host='localhost', port=8000)
      '';

  typress-query-script = pkgs.writeShellScript "typress-query" ''
    SERVER_URL="http://localhost:8000/generate"

    if ! ${pkgs.curl}/bin/curl -s --max-time 1 -o /dev/null "$SERVER_URL"; then
      echo "[typress] Server not running, starting..." >&2
      ${pkgs.coreutils}/bin/nohup ${typress-server-script} > /tmp/typress-server.log 2>&1 &

      echo "[typress] Waiting for server to be ready (this may take a while on first load)..." >&2
      TRIES=0
      until ${pkgs.curl}/bin/curl -s --max-time 1 -o /dev/null "$SERVER_URL"; do
        sleep 1
        TRIES=$((TRIES + 1))
        if [ "$TRIES" -ge 120 ]; then
          echo "[typress] Server failed to start after 120s. Check /tmp/typress-server.log" >&2
          exit 1
        fi
      done
      echo "[typress] Server ready." >&2
    fi

    if [ -z "$1" ] || [ "$1" = "-" ]; then
      IMAGE_B64=$(${pkgs.coreutils}/bin/base64 -w 0)
    else
      IMAGE_B64=$(${pkgs.coreutils}/bin/base64 -w 0 "$1")
    fi
    ${pkgs.curl}/bin/curl -s -X POST "$SERVER_URL" \
      -H "Content-Type: application/json" \
      -d "$(${pkgs.jq}/bin/jq -n --arg image "$IMAGE_B64" '{image: $image}')" \
      | ${pkgs.jq}/bin/jq -r '.response'
  '';

in
pkgs.stdenv.mkDerivation {
  pname = "typress-tools";
  version = "0.1.0";

  nativeBuildInputs = [ pkgs.makeWrapper ];

  dontUnpack = true;

  installPhase = ''
    mkdir -p $out/bin
    cp ${typress-server-script} $out/bin/typress-server
    cp ${typress-query-script} $out/bin/typress-query
    chmod +x $out/bin/*
  '';
}
