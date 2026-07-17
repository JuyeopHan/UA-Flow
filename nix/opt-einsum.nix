{ lib, pythonPackages, fetchFromGitHub }:

pythonPackages.buildPythonPackage rec {
  pname = "opt-einsum";
  version = "3.4.0";
  format = "pyproject";

  src = fetchFromGitHub {
    owner = "dgasmith";
    repo = "opt_einsum";
    rev = "c15aec2c7dbbcaf5b9790b980f699bf295baa7d9";
    hash = "sha256-pE+TQmSnHcnj2lz548PQSlYTuzvCVutW4CUJtZjN6JI=";
  };

  nativeBuildInputs = with pythonPackages; [
    hatchling
    hatch-fancy-pypi-readme
    hatch-vcs
  ];

  env.HATCH_VCS_VERSION = version;

  doCheck = false;
  pythonImportsCheck = [ "opt_einsum" ];

  meta = with lib; {
    description = "Path optimization of einsum functions";
    homepage = "https://github.com/dgasmith/opt_einsum";
    license = licenses.mit;
    platforms = platforms.linux;
  };
}
