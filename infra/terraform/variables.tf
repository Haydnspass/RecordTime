variable "name" {
  description = "Prefix for every resource."
  type        = string
  default     = "recordtime"
}

variable "location" {
  description = "Hetzner location (fsn1, nbg1, hel1, ...)."
  type        = string
  default     = "fsn1"
}

variable "server_type" {
  description = "Hetzner server type of the single k3s node. cx32: 4 vCPU, 8 GB, about 7 EUR/month."
  type        = string
  default     = "cx32"
}

variable "k3s_version" {
  description = "k3s release channel or version."
  type        = string
  default     = "v1.33.5+k3s1"
}

variable "ssh_public_key" {
  description = "Public key for SSH as root (contents, not a path)."
  type        = string
}

variable "admin_cidrs" {
  description = "CIDRs allowed to reach SSH and the Kubernetes API, e.g. [\"203.0.113.4/32\"]."
  type        = list(string)
}

variable "cloudflare_account_id" {
  description = "Cloudflare account that owns the R2 bucket."
  type        = string
}

variable "bucket_name" {
  description = "R2 bucket for MAESTRO, corpora, the audio cache and runs."
  type        = string
  default     = "recordtime"
}

variable "bucket_location" {
  description = "R2 location hint (weur, eeur, enam, wnam, apac)."
  type        = string
  default     = "weur"
}
