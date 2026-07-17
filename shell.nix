{ pkgs ? import <nixpkgs> {}
}:
let
  withCuda = true;
  pythonPkgs = pkgs.python312Packages;
  torchFidelity = pkgs.callPackage ./nix/torch-fidelity.nix {
    pythonPackages = pythonPkgs;
    fetchFromGitHub = pkgs.fetchFromGitHub;
  };
  pydoclintOverlay = self: super: {
    pydoclint = pkgs.callPackage ./nix/pydoclint.nix {
      pythonPackages = self;
    };
  };
  clipOverlay = self: super: {
    clip = self.callPackage ./nix/clip.nix {
      pythonPackages = self;
      fetchFromGitHub = pkgs.fetchFromGitHub;
    };
  };
  aiohttpOverlay = self: super: {
    aiohttp = super.aiohttp.overridePythonAttrs (old: {
      doCheck = false;
    });
  };
  jupytextOverlay = self: super: {
    jupytext = super.jupytext.overridePythonAttrs (old: {
      doCheck = false;
    });
  };
  jupyterServerOverlay = self: super: {
    "jupyter-server" = super."jupyter-server".overridePythonAttrs (old: {
      disabledTests = (old.disabledTests or []) ++ [
        "test_execution_state"
      ];
    });
  };
  optEinsumOverlay = self: super: {
    opt_einsum = self.callPackage ./nix/opt-einsum.nix {
      pythonPackages = self;
      fetchFromGitHub = pkgs.fetchFromGitHub;
    };
  };
  psycopgNoCheckOverlay = self: super: {
    psycopg = super.psycopg.overridePythonAttrs (_old: {
      doCheck = false;
      pythonImportsCheck = [];
    });
    pytest-postgresql = super.pytest-postgresql.overridePythonAttrs (_old: {
      doCheck = false;
      pythonImportsCheck = [];
    });
  };

  python = ((pkgs.python312.override (o: {
    packageOverrides = pkgs.lib.composeManyExtensions [
      (o.packageOverrides or (_: _: {}))
      pydoclintOverlay
      clipOverlay
      aiohttpOverlay
      jupytextOverlay
      jupyterServerOverlay
      optEinsumOverlay
      psycopgNoCheckOverlay
    ];
  })).withPackages (p: with p; [

    hydra-core
    omegaconf
    ninja

    flake8
    usort
    ufmt
    tqdm
    black

    numpy
    opt_einsum
    jupyter
    jupytext
    scipy
    matplotlib
    torchdiffeq
    coverage
    torch-bin
    torchvision-bin
    torchmetrics
    torchFidelity
    wandb
    scikit-learn
    pillow
    seaborn
    pytest
    timm

    pydoclint
    typing-extensions

    einops
    diffusers
    tensorboard
    accelerate

    clip
  ])).override (args: { ignoreCollisions = true; });

  torchrunWrapper = pkgs.writeShellScriptBin "torchrun" ''
    # Ensure torchrun uses the dev shell Python with shared deps.
    exec ${python}/bin/python -m torch.distributed.run "$@"
  '';

in
pkgs.mkShell {
  name = "uaflow-shell";
  nativeBuildInputs = [
    torchrunWrapper
    python
    pkgs.pre-commit
  ] ++ (with pkgs; [
    gcc
  ] ++ (lib.optional withCuda (with cudaPackages; [
    cudatoolkit
  ])));

  # The following shell hook is needed for non-NixOS systems (tested on Ubuntu).
  # Symlinks the host NVIDIA driver libraries into a temporary directory so that
  # CUDA-enabled PyTorch can find libcuda, libEGL_nvidia, and libnvidia at runtime.
  shellHook = ''
    ARCH=$(uname -m)
    LIBEGL_FILES=/usr/lib/''${ARCH}-linux-gnu/libEGL_nvidia*
    LIBCUDA_FILES=/usr/lib/''${ARCH}-linux-gnu/libcuda*
    LIBNVIDIA_FILES=/usr/lib/''${ARCH}-linux-gnu/libnvidia*
    TMPDIR=$(mktemp -d)
    function cleanup {
      rm -rf "$TMPDIR"
    }
    trap cleanup EXIT
    if compgen -G "/usr/lib/''${ARCH}-linux-gnu/libcuda*" > /dev/null 2>&1; then
      for file in $LIBEGL_FILES; do
        [ -e "$file" ] && ln -s "$file" "$TMPDIR/$(basename "$file")"
      done
      for file in $LIBCUDA_FILES; do
        [ -e "$file" ] && ln -s "$file" "$TMPDIR/$(basename "$file")"
      done
      for file in $LIBNVIDIA_FILES; do
        [ -e "$file" ] && ln -s "$file" "$TMPDIR/$(basename "$file")"
      done
      export LD_LIBRARY_PATH=$TMPDIR
    fi
    PYTHON_SITE_PACKAGES="$(${python}/bin/python <<'PY'
import site
import sys
sys.stdout.write(":".join(site.getsitepackages()))
PY
)"
    if [ -n "$PYTHON_SITE_PACKAGES" ]; then
      export PYTHONPATH="$PYTHON_SITE_PACKAGES${PYTHONPATH:+:$PYTHONPATH}"
    fi
  '';
}
