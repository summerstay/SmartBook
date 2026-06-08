# ARL SmartBook Frontend 2025

This repository holds the older news version of the [SmartBook Demo on the Ukraine-Russian War Scenario from 2023](https://blenderdemo.com/smartbook), modified for ARL usage in 2025. This frontend interface is based on the [SmartBookDemo repository](https://github.com/duynguyen2001/SmartBookDemo) which uses [vuesence-book](https://github.com/vuesence/vuesence-book/tree/master).


The data currently in this repo are three 2-week periods of the Ukraine-Russia War from Sept 16 - Oct 30, 2022.

To change the data source: 
- provide a new `vbcfg.json` and `pages/*.md` files. Note: when generating these .md files, don't include the ? in the filename. It breaks the viewer.
- to change the website header, edit the field `header-title` in index.html.


# Installation

## Mac 

The frontend has been successfully deployed and built on a MacBook Pro, Apple M1 Max, Sonoma 14.3.

1. Install Nginx (pronounced "engine-x")

```
brew install nginx
```

2. Determine where nginx was installed

```
where nginx
```

If `/opt/homebrew/bin/nginx`:
- The config file `/opt/homebrew/etc/nginx/nginx.conf` provides the location of the files to be served. This is set to `/opt/homebrew/var/www` by default. A copy of this config has been placed in the `config` directory in this repo for reference, if needing to be adjusted. 

If `/usr/local/bin/nginx`: 
- The config file `/usr/local/etc/nginx/nginx.conf.default` provides the location of the files to be served. This is set to `/usr/local/var/www` by default. A copy of this config has been placed in the `config` directory in this repo for reference, if needing to be adjusted. 



3. Copy Local files

If nginx was installed in `/opt/homebrew/`:
```
cd www/
cp -r . /opt/homebrew/var/www/
```

If nginx was installed in `/usr/local/`:

```
cd www/
cp -r . /usr/local/var/www/
```


## Ubuntu

The frontend has been successfully deployed and built on an HP Zbook, Ubuntu 22.04. 

1. Install Nginx (pronounced "engine-x")
```
apt install nginx
```

For Ubtuntu, the config file `/etc/nginx/sites-available/default` provides the location of the files to be served. This is set to `/var/www/html` by default. A copy of this config has been placed in the `config` directory in this repo for reference, if needing to be adjusted. 


2. Copy Local files

```
cd www/
sudo cp -r . /var/www/html/
```


# Deployment

On a mac: 

```
brew services start nginx
```

On ubuntu: 
```
sudo nginx
```

Navigate to `localhost:8080`

To terminate the server:
```
nginx -s stop
```

To reload the server (if needed):
```
nginx -s reload
```


# (Optional) Rebuild SmartBook Frontend

All the code required to run the frontend have been placed in the `www` directory in this repository. Building the code from scratch will create a `dist` directory which can be similarlyy copied in its entirety to either the `/opt/homebrew/var/www` or `/var/www/html` directories. The build may fail, which is why the files are provided. 


1. Install npm 

On a mac: `brew install npm`. npm version == 10.2.4

On ubuntu: `apt install npm`. npm version = 10.9.2

2. Build the code

```
cd /path/to/arl-smartbook-frontend/
npm install @vuesence/book --save
npm run build # this may give an error
npm update
npm run build
```

After this process, you will proceed to follow the instructions to copy the newly created `dist` directory into the locations specified above. 

Note, the working files in `www` were created by building the original [vuesence-book code](https://github.com/vuesence/vuesence-book/tree/master) and copying the smartbook data. The [SmartBookDemo repository](https://github.com/duynguyen2001/SmartBookDemo) did not successfully build.