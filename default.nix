# # default.nix
{ pkgs ? import <nixpkgs> { config.allowUnfree = true; } }:
pkgs.callPackage ./server.nix {
  # quantization_bits = 8;
}
