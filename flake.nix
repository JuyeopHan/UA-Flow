{
  inputs = {
    flake-utils.url = "github:numtide/flake-utils";
    # To update, see https://hydra.nixos-cuda.org/eval/3114#tabs-inputs
    nixpkgs.url = "github:NixOS/nixpkgs/677fbe97984e7af3175b6c121f3c39ee5c8d62c9";
  };

  nixConfig = {
    extra-substituters = [
      "https://nix-community.cachix.org"
      "https://cache.nixos-cuda.org"
    ];
    extra-trusted-public-keys = [
      "nix-community.cachix.org-1:mB9FSh9qf2dCimDSUo8Zy7bkq5CX+/rkCWyvRCYg3Fs="
      "cache.nixos-cuda.org:74DUi4Ye579gUqzH4ziL9IyiJBlDpMRn9MBN8oNan9M="
    ];
    bash-prompt = "\[uaflow-dev:\\w\]$ ";
  };

  outputs = { self, nixpkgs, flake-utils}: flake-utils.lib.eachDefaultSystem (
    system: let
      pkgs = import nixpkgs {
        inherit system;
        config = {
          allowUnfree = true;
          cudaSupport = system == "x86_64-linux";
        };
      };
    in {
      devShells.default = (import ./shell.nix {
        inherit pkgs;}
      );
    });
}