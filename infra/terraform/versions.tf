terraform {
  required_version = ">= 1.6"
  required_providers {
    hcloud = {
      source  = "hetznercloud/hcloud"
      version = "~> 1.72"
    }
    cloudflare = {
      source  = "cloudflare/cloudflare"
      version = "~> 5.30"
    }
  }
}

# Credentials come from the environment, never from files in the repo:
#   HCLOUD_TOKEN          Hetzner Cloud project API token (read & write)
#   CLOUDFLARE_API_TOKEN  Cloudflare API token with "Workers R2 Storage: Edit"
provider "hcloud" {}
provider "cloudflare" {}
