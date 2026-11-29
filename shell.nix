# Pinned toolchain for VI Assistant: Rust + Python test deps.
# Same file for home, host realise and the offline sandbox guest.
#   nix-shell shell.nix --run 'cargo clippy --workspace --all-targets -- -D warnings'
# nixpkgs rev = the one in the host's /etc/nixos/flake.lock (already in the host store).
# sha256 = flake.lock narHash converted to nix32 (`nix hash convert --to nix32`).
let
  pkgs = import (builtins.fetchTarball {
    url = "https://github.com/nixos/nixpkgs/archive/6fcc160353f63555b560f25588925133c8f61f2a.tar.gz";
    sha256 = "0rmvi7fa3brb2zvj8y3dzl819q33xjrw0j95wwxqhb099kwhp3y4";
  }) { };
in
# mkShell (not mkShellNoCC): needs the cc-wrapper and make for llama.cpp's cmake build.
pkgs.mkShell {
  # bindgenHook sets LIBCLANG_PATH and the libc include flags for bindgen.
  nativeBuildInputs = [ pkgs.rustPlatform.bindgenHook ];
  packages = with pkgs; [
    # bashInteractive: mkShell's default bash lacks the compgen builtin that jobs/*.sh use.
    bashInteractive
    cargo rustc rustfmt clippy
    cmake pkg-config openssl gnumake
    (python3.withPackages (p: [ p.numpy p.scipy p.scikit-learn p.soundfile ]))
  ];
}
