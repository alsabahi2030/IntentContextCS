"""
Context Extraction via srcML
Extracts caller, callee, sibling, class attribute, and project contexts
from Java source code repositories.
"""

import os
import subprocess
import json
from typing import Dict, List, Optional, Tuple
from lxml import etree
from tqdm import tqdm


SRCML_NS = {"src": "http://www.srcML.org/srcML/src"}


class ContextExtractor:
    """Extract contextual entities from Java repositories using srcML."""

    def __init__(self, srcml_path: str = "srcml", clone_dir: str = "data/raw/repos"):
        self.srcml_path = srcml_path
        self.clone_dir = clone_dir

    def clone_repo(self, repo_url: str) -> Optional[str]:
        """Clone a repository and return the local path."""
        repo_name = repo_url.rstrip("/").split("/")[-1]
        owner = repo_url.rstrip("/").split("/")[-2]
        local_path = os.path.join(self.clone_dir, f"{owner}_{repo_name}")

        if os.path.exists(local_path):
            return local_path

        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, local_path],
                capture_output=True, timeout=120, check=True
            )
            return local_path
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"  Failed to clone {repo_url}: {e}")
            return None

    def parse_java_file(self, java_file: str) -> Optional[etree._Element]:
        """Parse a Java file using srcML and return the XML tree."""
        try:
            result = subprocess.run(
                [self.srcml_path, java_file],
                capture_output=True, timeout=30
            )
            if result.returncode != 0:
                return None
            return etree.fromstring(result.stdout)
        except Exception:
            return None

    def extract_methods(self, xml_root: etree._Element) -> List[Dict]:
        """Extract all method declarations from srcML XML."""
        methods = []
        for func in xml_root.findall(".//src:function", SRCML_NS):
            name_elem = func.find("src:name", SRCML_NS)
            if name_elem is None or name_elem.text is None:
                continue

            # Get full method text
            method_text = etree.tostring(func, method="text", encoding="unicode")

            # Get parameter list
            params = []
            param_list = func.find(".//src:parameter_list", SRCML_NS)
            if param_list is not None:
                for param in param_list.findall(".//src:parameter/src:decl", SRCML_NS):
                    ptype = param.find("src:type/src:name", SRCML_NS)
                    pname = param.find("src:name", SRCML_NS)
                    if ptype is not None and pname is not None:
                        params.append(f"{ptype.text} {pname.text}")

            methods.append({
                "name": name_elem.text,
                "params": params,
                "signature": f"{name_elem.text}({', '.join(params)})",
                "body": method_text.strip(),
                "xml_element": func,
            })
        return methods

    def extract_class_attributes(self, xml_root: etree._Element) -> List[str]:
        """Extract class-level field declarations."""
        attributes = []
        for cls in xml_root.findall(".//src:class", SRCML_NS):
            for decl in cls.findall("src:block/src:decl_stmt/src:decl", SRCML_NS):
                attr_text = etree.tostring(decl, method="text", encoding="unicode").strip()
                if attr_text:
                    attributes.append(attr_text.rstrip(";") + ";")
        return attributes

    def extract_package_info(self, xml_root: etree._Element) -> Dict[str, str]:
        """Extract package and class name."""
        package = ""
        pkg_elem = xml_root.find(".//src:package/src:name", SRCML_NS)
        if pkg_elem is not None:
            package = etree.tostring(pkg_elem, method="text", encoding="unicode").strip()

        class_name = ""
        cls_elem = xml_root.find(".//src:class/src:name", SRCML_NS)
        if cls_elem is not None:
            class_name = cls_elem.text or ""

        return {"package": package, "class_name": class_name}

    def extract_call_relations(self, methods: List[Dict]) -> Dict[str, Dict[str, List[str]]]:
        """Extract caller-callee relationships from method bodies."""
        method_names = {m["name"] for m in methods}
        relations = {}

        for method in methods:
            mname = method["name"]
            body = method["body"]
            callees = []
            for other in method_names:
                if other != mname and f"{other}(" in body:
                    callees.append(other)

            relations[mname] = {"callees": callees, "callers": []}

        # Invert to get callers
        for mname, rels in relations.items():
            for callee in rels["callees"]:
                if callee in relations:
                    relations[callee]["callers"].append(mname)

        return relations

    def extract_contexts_for_method(
        self,
        target_method: Dict,
        all_methods: List[Dict],
        class_attributes: List[str],
        package_info: Dict[str, str],
        call_relations: Dict[str, Dict[str, List[str]]],
    ) -> Dict[str, str]:
        """Extract all five context types for a target method."""
        mname = target_method["name"]
        rels = call_relations.get(mname, {"callees": [], "callers": []})
        method_map = {m["name"]: m for m in all_methods}

        # Callee context: methods called by target
        callee_bodies = []
        for cname in rels["callees"]:
            if cname in method_map:
                callee_bodies.append(method_map[cname]["body"])

        # Caller context: methods that call target
        caller_bodies = []
        for cname in rels["callers"]:
            if cname in method_map:
                caller_bodies.append(method_map[cname]["body"])

        # Sibling context: other methods in the same class (signatures only)
        sibling_sigs = []
        for m in all_methods:
            if m["name"] != mname:
                sibling_sigs.append(m["signature"])

        # Class attribute context
        attr_text = "\n".join(class_attributes) if class_attributes else "N/A"

        # Project context
        proj_text = f"package {package_info['package']}; class {package_info['class_name']}"

        return {
            "callee": "\n\n".join(callee_bodies) if callee_bodies else "N/A",
            "caller": "\n\n".join(caller_bodies) if caller_bodies else "N/A",
            "sibling": "\n".join(sibling_sigs) if sibling_sigs else "N/A",
            "class_attribute": attr_text,
            "project": proj_text,
        }

    def process_repository(self, repo_path: str) -> List[Dict]:
        """Process all Java files in a repository and extract contexts."""
        results = []

        for root, dirs, fnames in os.walk(repo_path):
            for fname in fnames:
                if not fname.endswith(".java"):
                    continue

                java_path = os.path.join(root, fname)
                xml_root = self.parse_java_file(java_path)
                if xml_root is None:
                    continue

                methods = self.extract_methods(xml_root)
                if not methods:
                    continue

                attributes = self.extract_class_attributes(xml_root)
                pkg_info = self.extract_package_info(xml_root)
                call_rels = self.extract_call_relations(methods)

                for method in methods:
                    contexts = self.extract_contexts_for_method(
                        method, methods, attributes, pkg_info, call_rels
                    )
                    results.append({
                        "method_name": method["name"],
                        "method_signature": method["signature"],
                        "method_body": method["body"],
                        "file_path": java_path,
                        "contexts": contexts,
                    })

        return results
