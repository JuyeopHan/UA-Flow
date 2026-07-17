{ pythonPackages
, fetchPypi
}:

pythonPackages.buildPythonApplication rec {
  pname = "pydoclint";
  version = "0.5.9";
  format = "pyproject";

  src = fetchPypi {
    inherit pname version;
    sha256 = "sha256-4gD5ZKXZ+7sv8QeL18tUM6BWTSSCtqG6G+hI9mvEkk8=";
  };

  nativeBuildInputs = [
    pythonPackages."poetry-core"
  ];

  propagatedBuildInputs = [
    pythonPackages.click
    pythonPackages.rich
    pythonPackages.tomli
    pythonPackages."typing-extensions"
  ];

  doCheck = false;
}
