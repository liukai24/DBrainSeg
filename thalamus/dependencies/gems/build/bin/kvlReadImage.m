function varargout = kvlReadImage( varargin )
%
%

numberOfOutputs = 2;
if nargout > numberOfOutputs
  error( 'Too many outputs requested' )
end

output = cell( 1, numberOfOutputs );
[ output{:} ] = kvlGEMSMatlab( 'ReadImage', varargin{:} );

for i = 1 : nargout
  varargout{ i } = output{ i };
end
