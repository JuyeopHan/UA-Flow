{ pythonPackages, fetchFromGitHub }:

pythonPackages.buildPythonPackage rec {
  pname = "torch-fidelity";
  version = "0.3.0";
  format = "pyproject";

  src = fetchFromGitHub {
    owner = "toshas";
    repo = "torch-fidelity";
    rev = "refs/tags/v${version}";
    sha256 = "sha256-m5AHrKONjc+M9rQP1Mue0ys67R/BhVbeq0oTRrMRgTM=";
  };

  doCheck = false;

  propagatedBuildInputs = with pythonPackages; [
    numpy
    pillow
    scipy
    torchvision-bin
    tqdm
  ];
}
