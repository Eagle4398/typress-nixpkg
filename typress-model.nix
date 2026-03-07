{ pkgs, model ? "2.6B", total_ut_steps ? 4 }:
let

  model = {
      commit = "e64972ba51d9f02630bb915fbc2349b8e9621f3b";
      repo = "paran3xus/typress_ocr";
      hash = "sha256-4M3UWvmGPakYog+d+Vw9c0VQgjLvCoKIeCI5FuDrhsc=";
  };


  typress-model-raw = pkgs.fetchgit {
    url = "https://huggingface.co/${model.repo}";
    rev = model.commit;
    fetchLFS = true;
    hash = model.hash;
  };

  # typress-model = pkgs.runCommand "typress-model-configured" {
  #   # nativeBuildInputs = [ pkgs.jq ];
  # } ''
  #   # mkdir -p $out
  #   #
  #   # for f in ${typress-model-raw}/*; do
  #   #   ln -s "$f" $out/$(basename "$f")
  #   # done
  #   #
  #   # rm $out/config.json 
  #   #
  #   # jq '.total_ut_steps = ${toString total_ut_steps}' \
  #   #   ${typress-model-raw}/config.json > $out/config.json
  #   #
  #   # rm  $out/modeling_ouro.py
  #   # cp ${./modeling_ouro.py} $out/modeling_ouro.py
  # '';
in typress-model-raw
