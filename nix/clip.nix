{ pythonPackages, fetchFromGitHub }:

pythonPackages.buildPythonPackage rec {
  pname = "clip";
  version = "1.0";
  format = "setuptools";

  src = fetchFromGitHub {
    owner = "openai";
    repo = "CLIP";
    rev = "dcba3cb2e2827b402d2701e7e1c7d9fed8a20ef1";
    hash = "sha256-+urF5nYnGQi+s69du51ckUPLAw19kTsOt+ngVr9pX5I=";
  };

  propagatedBuildInputs = with pythonPackages; [
    ftfy
    packaging
    regex
    tqdm
    torch
    torchvision
  ];

  doCheck = false;
  pythonImportsCheck = [ "clip" ];
}
